"""Resolution-scaling latency: 4K dense vs sparse (RetiGate-gated) inference.

The v1 of this script timed a single frame with ``perf_counter`` around
one ``model.predict()`` call. That is insufficient for an efficiency
claim (no warmup, no median, no CUDA events). This rewrite:

  * runs N frames per condition with a per-condition warmup;
  * uses CUDA events on GPU, perf_counter on CPU (recorded);
  * holds ``imgsz`` explicit and identical for dense and sparse;
  * uses ``get_roi_bbox_with_diag`` so the ROI-formation diagnostics
    (fallback_hit_rate, area distribution, contour count) end up in the
    CSV alongside the timing;
  * stamps ``RetinaCore.stamp()`` + git hash + device + torch/ultralytics
    versions into the CSV header so cross-machine comparison is
    provenanced (Fig 4 requires this).

The reported speedup is ``dense_median / sparse_median`` on the same
sequence, same imgsz, same device. If the two are on different devices,
the script refuses to compute a ratio and states the raw numbers only.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from retigate import RetinaCore  # noqa: E402
from retigate.utils.provenance import git_hash, write_stamped_csv  # noqa: E402

DATA_ROOT = REPO_ROOT / "data" / "kitti" / "data_tracking_image" / "image_02"
# KITTI Tracking test split (paper §4.2). Val split is 0000-0006 (used for
# tau selection); the test split below is what every dataset-wide efficiency
# claim must be evaluated on. The v1 script defaulted to a single sequence
# (0007), which was xqjg's original critique.
TEST_SEQUENCES = [f"{i:04d}" for i in range(7, 21)]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11m.pt")
    ap.add_argument("--split", choices=["test"], default="test",
                    help="Dataset split shortcut; currently only KITTI test (0007..0020).")
    ap.add_argument("--seqs", nargs="+", default=TEST_SEQUENCES,
                    help="Sequences to time (default: KITTI test split 0007..0020).")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="Detector input size; same for dense and sparse.")
    ap.add_argument("--upscale", nargs=2, type=int, default=(3840, 2160),
                    metavar=("W", "H"),
                    help="Target frame size (default: 4K).")
    ap.add_argument("--gate-shape", nargs=2, type=int, default=(1242, 375),
                    metavar=("W", "H"),
                    help="Downsample size fed to the RetiGate gate.")
    ap.add_argument("--n-frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--device", default=None,
                    help="'cuda:0' / 'cpu' / etc. Default: cuda if available.")
    ap.add_argument("--half", action="store_true",
                    help="fp16 inference (CUDA only).")
    ap.add_argument("--out-csv", default=None)
    return ap.parse_args()


def time_ms_perf_counter(fn):
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000.0


def process_seq(seq: str, model, retina, predict_kwargs, use_cuda,
                UW, UH, GW, GH, n_frames, warmup):
    """Return (per_frame_rows, per_seq_summary_row) for a single sequence."""
    import torch
    frame_paths = sorted((DATA_ROOT / seq).glob("*.png"))[: n_frames + warmup]
    if not frame_paths:
        print(f"  warning: no frames in {DATA_ROOT / seq}", file=sys.stderr)
        return [], None

    per_frame: list[dict] = []
    dense_wall: list[float] = []
    sparse_wall: list[float] = []
    sens: list[float] = []
    dense_cuda: list[float] = []
    sparse_cuda: list[float] = []
    roi_pcts: list[float] = []
    fallback_hits = 0

    for i, fp in enumerate(frame_paths):
        img_raw = cv2.imread(str(fp))
        if img_raw is None:
            continue
        img_up = cv2.resize(img_raw, (UW, UH))

        t_dense = time_ms_perf_counter(
            lambda: model.predict(img_up, **predict_kwargs)
        )
        t_dense_cu = float("nan")
        if use_cuda:
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model.predict(img_up, **predict_kwargs)
            e.record()
            torch.cuda.synchronize()
            t_dense_cu = s.elapsed_time(e)

        t0 = time.perf_counter()
        img_small = cv2.resize(img_up, (GW, GH))
        gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
        rout = retina.process_frame(gray)
        roi_small, diag = retina.get_roi_bbox_with_diag(rout, frame_shape=img_small.shape)
        t_sens_ms = (time.perf_counter() - t0) * 1000.0
        if diag.get("fallback_hit"):
            fallback_hits += 1

        if roi_small is None:
            crop = img_up
            roi_pct = 100.0
        else:
            sx, sy = UW / GW, UH / GH
            x1 = int(roi_small[0] * sx); y1 = int(roi_small[1] * sy)
            x2 = int(roi_small[2] * sx); y2 = int(roi_small[3] * sy)
            crop = img_up[y1:y2, x1:x2]
            roi_pct = (x2 - x1) * (y2 - y1) / (UW * UH) * 100.0

        t_sparse = time_ms_perf_counter(
            lambda: model.predict(crop, **predict_kwargs)
        )
        t_sparse_cu = float("nan")
        if use_cuda:
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            _ = model.predict(crop, **predict_kwargs)
            e.record()
            torch.cuda.synchronize()
            t_sparse_cu = s.elapsed_time(e)

        if i >= warmup:
            dense_wall.append(t_dense); sparse_wall.append(t_sparse); sens.append(t_sens_ms)
            roi_pcts.append(roi_pct)
            if use_cuda:
                dense_cuda.append(t_dense_cu); sparse_cuda.append(t_sparse_cu)
            per_frame.append({
                "seq": seq, "frame_i": i,
                "t_dense_wall_ms": t_dense, "t_sparse_wall_ms": t_sparse,
                "t_sensing_ms": t_sens_ms,
                "t_dense_cuda_ms": t_dense_cu, "t_sparse_cuda_ms": t_sparse_cu,
                "roi_area_pct": roi_pct,
                "fallback_hit": bool(diag.get("fallback_hit")),
                "n_contours": int(diag.get("n_contours", 0)),
            })

    if not per_frame:
        return [], None

    d_med = float(np.median(dense_wall))
    s_med = float(np.median(sparse_wall))
    d_med_cu = float(np.median(dense_cuda)) if dense_cuda else float("nan")
    s_med_cu = float(np.median(sparse_cuda)) if sparse_cuda else float("nan")
    summary = {
        "seq": seq,
        "n_frames": len(per_frame),
        "dense_wall_med_ms": d_med,
        "sparse_wall_med_ms": s_med,
        "sensing_med_ms": float(np.median(sens)),
        "dense_cuda_med_ms": d_med_cu,
        "sparse_cuda_med_ms": s_med_cu,
        "roi_area_med_pct": float(np.median(roi_pcts)),
        "roi_area_p95_pct": float(np.percentile(roi_pcts, 95)),
        "fallback_hit_rate": fallback_hits / len(per_frame),
        "speedup_wall_med": d_med / s_med if s_med > 0 else float("nan"),
        "speedup_cuda_med": (d_med_cu / s_med_cu
                             if (dense_cuda and s_med_cu > 0) else float("nan")),
    }
    return per_frame, summary


def main() -> int:
    args = parse_args()

    import torch
    from ultralytics import YOLO
    import ultralytics

    weights_path = REPO_ROOT / args.weights
    if not weights_path.exists():
        print(f"error: {weights_path} not found", file=sys.stderr)
        return 1

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    if args.half and not use_cuda:
        print("warning: --half ignored on non-CUDA device", file=sys.stderr)
        args.half = False

    UW, UH = args.upscale
    GW, GH = args.gate_shape

    model = YOLO(str(weights_path))
    model.to(device)
    retina = RetinaCore.golden_baseline()

    predict_kwargs = {"imgsz": args.imgsz, "device": device, "verbose": False}
    if args.half:
        predict_kwargs["half"] = True

    if args.split == "test" and args.seqs == TEST_SEQUENCES:
        args.seqs = TEST_SEQUENCES

    print(f"CORE_VERSION={retina.CORE_VERSION}  git={git_hash(REPO_ROOT)}  "
          f"device={device}  imgsz={args.imgsz}  "
          f"precision={'fp16' if args.half else 'fp32'}")
    print(f"upscale=({UW}x{UH})  gate=({GW}x{GH})  seqs={args.seqs}  "
          f"n_frames={args.n_frames} warmup={args.warmup}\n")

    all_per_frame: list[dict] = []
    summaries: list[dict] = []
    for seq in args.seqs:
        pf, summary = process_seq(seq, model, retina, predict_kwargs, use_cuda,
                                  UW, UH, GW, GH, args.n_frames, args.warmup)
        if summary is None:
            continue
        all_per_frame.extend(pf)
        summaries.append(summary)
        print(f"  seq {summary['seq']}  n={summary['n_frames']:>4}  "
              f"dense_wall={summary['dense_wall_med_ms']:6.2f}ms  "
              f"sparse_wall={summary['sparse_wall_med_ms']:6.2f}ms  "
              f"sensing={summary['sensing_med_ms']:5.2f}ms  "
              f"area_med={summary['roi_area_med_pct']:5.2f}%  "
              f"fb={summary['fallback_hit_rate']*100:4.1f}%  "
              f"speedup_wall={summary['speedup_wall_med']:.3f}x"
              + (f"  speedup_cuda={summary['speedup_cuda_med']:.3f}x"
                 if not np.isnan(summary['speedup_cuda_med']) else ""))

    # ---- aggregate: micro (frame-weighted) and macro (seq-weighted) ----
    if summaries:
        total_dense_wall = sum(s["dense_wall_med_ms"] * s["n_frames"] for s in summaries)
        total_sparse_wall = sum(s["sparse_wall_med_ms"] * s["n_frames"] for s in summaries)
        n_all = sum(s["n_frames"] for s in summaries)
        micro_speedup = total_dense_wall / total_sparse_wall if total_sparse_wall > 0 else float("nan")
        macro_speedup = float(np.mean([s["speedup_wall_med"] for s in summaries]))
        min_su = min(s["speedup_wall_med"] for s in summaries)
        max_su = max(s["speedup_wall_med"] for s in summaries)
        print()
        print(f"  AGG  n_seqs={len(summaries)}  n_frames={n_all}")
        print(f"       wall_speedup   micro={micro_speedup:.3f}x   macro={macro_speedup:.3f}x   "
              f"min={min_su:.3f}x   max={max_su:.3f}x")
        if all(not np.isnan(s["speedup_cuda_med"]) for s in summaries):
            micro_cu = (sum(s["dense_cuda_med_ms"] * s["n_frames"] for s in summaries)
                        / sum(s["sparse_cuda_med_ms"] * s["n_frames"] for s in summaries))
            macro_cu = float(np.mean([s["speedup_cuda_med"] for s in summaries]))
            min_cu = min(s["speedup_cuda_med"] for s in summaries)
            max_cu = max(s["speedup_cuda_med"] for s in summaries)
            print(f"       cuda_speedup   micro={micro_cu:.3f}x   macro={macro_cu:.3f}x   "
                  f"min={min_cu:.3f}x   max={max_cu:.3f}x")

    # ---- provenance + CSVs ----
    stamp = retina.stamp()
    provenance = {
        **stamp, "git": git_hash(REPO_ROOT),
        "seqs": ",".join(args.seqs),
        "imgsz": args.imgsz,
        "upscale_w": UW, "upscale_h": UH,
        "gate_shape_w": GW, "gate_shape_h": GH,
        "device": device,
        "precision": "fp16" if args.half else "fp32",
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "weights": weights_path.name,
        "n_frames_per_seq": args.n_frames,
        "warmup": args.warmup,
    }

    stem = f"19_scale_to_4k_imgsz{args.imgsz}_{provenance['precision']}_" \
           f"{'cuda' if use_cuda else 'cpu'}"
    out_dir = REPO_ROOT / "results" / "03_Efficiency_Logs"
    per_seq_csv = Path(args.out_csv) if args.out_csv else out_dir / f"{stem}_perseq.csv"
    per_frame_csv = out_dir / f"{stem}_perframe.csv"
    write_stamped_csv(per_seq_csv, provenance, None, summaries)
    if all_per_frame:
        write_stamped_csv(per_frame_csv, provenance, None, all_per_frame)
    print(f"\nWrote per-seq  -> {per_seq_csv}")
    print(f"Wrote per-frame -> {per_frame_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
