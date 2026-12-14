"""Per-stage latency breakdown for the RetiGate gate.

Instruments exactly what ``RetinaCore.process_frame`` does under the frozen
v2.0 hot path:

  Stage 0 (VOS)   only when both ``use_vos`` AND ``state_warp`` are on;
                   the default (``state_warp=False``) reports 0 ms for this
                   stage, and the state-warp ablation row can be produced by
                   passing ``--state-warp``.
  Stage 1 (DoG)   separable Gaussians via ``sepFilter2D``.
  Stages 2-3       leaky integration, global inhibition.
  Stage 4 (ROI)   ``get_roi_bbox`` on the active mask.

Every CSV row carries the ``RetinaCore.stamp()`` provenance (core version,
tau, ablation flags) plus the git hash and image size. This closes the I-3
class of bug where a script was silently running at a non-paper operating
point.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retigate import RetinaCore  # noqa: E402

DATA_ROOT = REPO_ROOT / "data" / "kitti" / "data_tracking_image" / "image_02"


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "nogit"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="0007")
    ap.add_argument("--n-frames", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--tau", type=float, default=None,
                    help="Override RetinaCore.threshold (default = golden 0.10).")
    ap.add_argument("--state-warp", action="store_true",
                    help="Enable A2 state warping (off by default in v2.0).")
    ap.add_argument("--dense-ref-ms", type=float, default=None,
                    help="Optional dense-detector reference latency for the bar chart.")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-fig", default=None)
    return ap.parse_args()


def timed_stage(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    args = parse_args()

    seq_dir = DATA_ROOT / args.seq
    img_paths = sorted(seq_dir.glob("*.png"))[: args.n_frames + args.warmup]
    if not img_paths:
        print(f"Error: no images in {seq_dir}", file=sys.stderr)
        return 1

    retina = RetinaCore.golden_baseline()
    if args.tau is not None:
        retina.threshold = args.tau
    retina.state_warp = args.state_warp
    if args.state_warp:
        retina.use_vos = True
    # A second, identically-configured instance whose sole job is to run the
    # real process_frame + get_roi_bbox for end-to-end timing on the same
    # frame sequence. Both instances see the same inputs in the same order
    # and are therefore in the same numeric state at any point.
    retina_ete = RetinaCore.golden_baseline()
    if args.tau is not None:
        retina_ete.threshold = args.tau
    retina_ete.state_warp = args.state_warp
    if args.state_warp:
        retina_ete.use_vos = True
    ghash = git_hash()
    stamp = retina.stamp()

    out_csv = Path(args.out_csv) if args.out_csv else (
        REPO_ROOT / "results" / "03_Efficiency_Logs"
        / f"30_latency_breakdown_seq{args.seq}_"
          f"{stamp['core_version']}_tau{stamp['tau']}"
          f"{'_warp' if args.state_warp else ''}.csv"
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_fig = Path(args.out_fig) if args.out_fig else (
        REPO_ROOT / "figures" / "fig9_latency_breakdown.png"
    )
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    print(f"CORE_VERSION = {stamp['core_version']}   git = {ghash}")
    print(f"seq = {args.seq}   frames = {len(img_paths)} "
          f"(warmup {args.warmup})   tau = {stamp['tau']}   "
          f"state_warp = {stamp['state_warp']}")

    stages = {
        "VOS (ORB+RANSAC)": [],
        "Spatial Filter (DoG)": [],
        "Temporal Integration": [],
        "Global Inhibition": [],
        "ROI Extraction": [],
    }
    end_to_end_ms: list[float] = []
    per_frame_rows: list[dict] = []

    img_h, img_w = None, None
    for i, img_path in enumerate(img_paths):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_h, img_w = img.shape[:2]

        # End-to-end: real process_frame + get_roi_bbox on the parallel
        # instance. Timed with one perf_counter around the two calls; this
        # is the number the paper reports.
        t0 = time.perf_counter()
        out_ete = retina_ete.process_frame(gray)
        _ = retina_ete.get_roi_bbox(out_ete, frame_shape=img.shape)
        t_ete = (time.perf_counter() - t0) * 1000.0

        # Stage 0: VOS. Matches process_frame gating exactly.
        if retina.use_vos and retina.state_warp:
            _, t_vos = timed_stage(lambda: retina._vos_estimate_H(gray))
        else:
            t_vos = 0.0

        img_float = gray.astype(np.float32) / 255.0

        # Stage 1: separable DoG (matches sepFilter2D hot path).
        def _dog():
            m_c = cv2.sepFilter2D(img_float, -1,
                                  retina.m_center_k1d, retina.m_center_k1d,
                                  borderType=cv2.BORDER_REFLECT)
            m_s = cv2.sepFilter2D(img_float, -1,
                                  retina.m_surround_k1d, retina.m_surround_k1d,
                                  borderType=cv2.BORDER_REFLECT)
            return np.abs(m_c - m_s)
        m_bipolar, t_dog = timed_stage(_dog)

        # Stage 2: temporal leaky integration.
        def _iir():
            if retina.amacrine_state is None:
                retina.amacrine_state = np.zeros_like(m_bipolar)
            retina.amacrine_state = (
                retina.amacrine_decay * m_bipolar
                + (1 - retina.amacrine_decay) * retina.amacrine_state
            )
        _, t_iir = timed_stage(_iir)

        # Stage 3: global inhibition.
        def _ginh():
            if retina.use_global_inh:
                inh = (retina.amacrine_state
                       + retina.global_weight * np.mean(retina.amacrine_state))
            else:
                inh = retina.amacrine_state
            return np.maximum(0.0, m_bipolar - inh)
        m_ganglion, t_ginh = timed_stage(_ginh)

        # Stage 4: ROI extraction on the final mask.
        active_mask = m_ganglion > retina.threshold
        mock_out = {"active_mask": active_mask}
        _, t_roi = timed_stage(
            lambda: retina.get_roi_bbox(mock_out, frame_shape=img.shape)
        )

        retina.prev_gray = gray

        if i >= args.warmup:
            stages["VOS (ORB+RANSAC)"].append(t_vos)
            stages["Spatial Filter (DoG)"].append(t_dog)
            stages["Temporal Integration"].append(t_iir)
            stages["Global Inhibition"].append(t_ginh)
            stages["ROI Extraction"].append(t_roi)
            end_to_end_ms.append(t_ete)
            per_frame_rows.append({
                "frame_i": i,
                "t_vos_ms": t_vos,
                "t_dog_ms": t_dog,
                "t_iir_ms": t_iir,
                "t_ginh_ms": t_ginh,
                "t_roi_ms": t_roi,
                "t_end_to_end_ms": t_ete,
            })

    means = {k: float(np.mean(v)) for k, v in stages.items()}
    medians = {k: float(np.median(v)) for k, v in stages.items()}
    total_overhead = sum(means.values())

    print()
    print("=" * 70)
    print(f"RETIGATE SENSING OVERHEAD BREAKDOWN "
          f"({stamp['core_version']} @ tau={stamp['tau']})")
    print("=" * 70)
    for label, mean in means.items():
        pct = (mean / total_overhead) * 100 if total_overhead else 0.0
        print(f"  {label:<25}: {mean:6.3f} ms  (median {medians[label]:6.3f})  "
              f"({pct:4.1f}%)")
    print("-" * 70)
    print(f"  Sum of stage means       : {total_overhead:6.3f} ms")
    ete_mean = float(np.mean(end_to_end_ms))
    ete_med = float(np.median(end_to_end_ms))
    residual = ete_mean - total_overhead
    print(f"  End-to-end (mean)        : {ete_mean:6.3f} ms  (median {ete_med:6.3f})")
    print(f"  Residual (end-to-end - stage sum): {residual:+6.3f} ms")
    if args.dense_ref_ms is not None:
        print(f"  Dense detector reference : {args.dense_ref_ms:6.3f} ms")
        print(f"  Net vs stage sum         : {args.dense_ref_ms - total_overhead:+6.3f} ms")
        print(f"  Net vs end-to-end        : {args.dense_ref_ms - ete_mean:+6.3f} ms")
    print("=" * 70)

    with open(out_csv, "w", newline="") as f:
        provenance = {
            **stamp,
            "git": ghash,
            "seq": args.seq,
            "n_frames_timed": len(per_frame_rows),
            "warmup": args.warmup,
            "img_h": img_h, "img_w": img_w,
        }
        f.write("# " + ", ".join(f"{k}={v}" for k, v in provenance.items()) + "\n")
        w = csv.DictWriter(f, fieldnames=list(per_frame_rows[0].keys()))
        w.writeheader()
        w.writerows(per_frame_rows)
    print(f"\nWrote per-frame CSV -> {out_csv}")

    colors = ["#E74C3C", "#2980B9", "#27AE60", "#F39C12", "#16A085"]
    labels_wrapped = [k.replace(" ", "\n") for k in stages.keys()]
    mean_vals = list(means.values())

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    # VOS may be 0 by default -> matplotlib pie complains on a zero wedge.
    nonzero = [(v, l, c) for v, l, c in zip(mean_vals, labels_wrapped, colors) if v > 0]
    axes[0].pie([v for v, _, _ in nonzero],
                labels=[l for _, l, _ in nonzero],
                colors=[c for _, _, c in nonzero],
                autopct="%1.1f%%", startangle=90, pctdistance=0.85,
                textprops={"fontsize": 8})
    axes[0].set_title(f"RetiGate compute distribution "
                      f"({stamp['core_version']}, tau={stamp['tau']})",
                      fontweight="bold", fontsize=11)

    if args.dense_ref_ms is not None:
        cats = ["RetiGate\nOverhead", "Dense detector\n(reference)"]
        vals = [total_overhead, args.dense_ref_ms]
        bar_colors = ["#27AE60", "#E74C3C"]
    else:
        cats = ["RetiGate\nOverhead"]
        vals = [total_overhead]
        bar_colors = ["#27AE60"]
    bars = axes[1].bar(cats, vals, color=bar_colors, width=0.6)
    axes[1].set_ylabel("Latency (ms)", fontsize=11)
    axes[1].set_title("Compute budget", fontweight="bold", fontsize=11)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.5,
                     f"{h:.2f} ms", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_fig, dpi=300)
    print(f"Wrote figure    -> {out_fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
