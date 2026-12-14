#!/usr/bin/env python3
"""
experiments/03_Efficiency_Evaluations/36_dataset_efficiency.py

WACV Round-2 (P0-2, raised by ALL reviewers): efficiency was measured on a SINGLE
sequence (KITTI seq 0006). This replaces it with a DATASET-WIDE measurement across
the full KITTI Tracking test split on ONE device, and fixes three audit issues:

  * A1 (aggregation): effective speedup is the RATIO OF TOTAL TIMES
    (sum(dense) / sum(sparse)), NEVER the mean of per-frame ratios.
  * A3 (imgsz confound): dense and sparse are run at the SAME detector input size
    (--imgsz), so the speedup is attributable to spatial gating, not to feeding
    the sparse path a smaller tensor. This is the resolution-matched control.
  * A6 (sensing overhead): we report three honest speedups side by side:
        - inference-only     : sum(dense_inf) / sum(sparse_inf)              [conditional]
        - end-to-end serial  : sum(dense_inf) / sum(sensing + sparse_inf)   [pessimistic]
        - end-to-end pipeline : sum(dense_inf) / sum(max(sensing, sparse_inf)) [sensor+compute overlap]

For "inactive" frames (ROI is None or covers ~the whole frame) the sparse path
runs the FULL frame, i.e. it costs the same as dense (no free lunch). This is what
makes the dataset-wide effective number honest.

Latency uses CUDA events on GPU (accurate) and perf_counter on CPU.

Usage (Colab T4):
  python experiments/03_Efficiency_Evaluations/36_dataset_efficiency.py --models yolo11m --imgsz 640
  python .../36_dataset_efficiency.py --models yolo11m rtdetr-l --split test --imgsz 640
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[2]))
from retigate import RetinaCore

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
TAU = 0.10
FULL_AREA_FRAC = 0.95  # ROI >= 95% of frame counts as "inactive" (no saving)


def get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class Timer:
    """CUDA-event timer on GPU, perf_counter on CPU. Returns milliseconds."""
    def __init__(self, device):
        self.device = device
        self.cuda = device == "cuda"
        if self.cuda:
            import torch
            self.torch = torch
            self.s = torch.cuda.Event(enable_timing=True)
            self.e = torch.cuda.Event(enable_timing=True)

    def __enter__(self):
        if self.cuda:
            self.torch.cuda.synchronize()
            self.s.record()
        else:
            self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if self.cuda:
            self.e.record()
            self.torch.cuda.synchronize()
            self.ms = self.s.elapsed_time(self.e)
        else:
            self.ms = (time.perf_counter() - self.t0) * 1000


def load_detector(name, device):
    from ultralytics import YOLO, RTDETR
    weights = {
        "yolo11n": "models/yolo11n.pt",
        "yolo11m": "models/yolo11m.pt",
        "rtdetr-l": "models/rtdetr-l.pt",
    }[name]
    model = (RTDETR if name.startswith("rtdetr") else YOLO)(weights)
    model.to(device)
    return model


def infer(model, img, imgsz, conf, device):
    model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)


def run_model(name, seqs, imgsz, conf, max_frames, warmup, device):
    model = load_detector(name, device)
    tot = dict(dense=0.0, sparse_inf=0.0, sensing=0.0, pipe=0.0, serial=0.0,
               n=0, active=0)
    per_seq = []
    for seq in seqs:
        paths = sorted((IMG_DIR / seq).glob("*.png"))
        if max_frames:
            paths = paths[:max_frames]
        retina = RetinaCore.golden_baseline()
        retina.threshold = TAU  # matches golden_baseline default (0.10)
        s_dense = s_sparse = s_sens = s_pipe = s_serial = 0.0
        s_n = s_active = 0
        for i, p in enumerate(tqdm(paths, desc=f"{name} {seq}", leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # --- sensing (RetiGate) ---
            with Timer(device) as t:
                out = retina.process_frame(gray)
                roi = retina.get_roi_bbox(out, frame_shape=img.shape)
            t_sens = t.ms

            # decide active vs inactive (no-saving) frame
            active = roi is not None and \
                (roi[2]-roi[0]) * (roi[3]-roi[1]) < FULL_AREA_FRAC * W * H
            crop = img[roi[1]:roi[3], roi[0]:roi[2]] if active else img
            if crop.size == 0:
                crop = img
                active = False

            # warmup the detector graph before timing
            if i < warmup:
                infer(model, img, imgsz, conf, device)
                infer(model, crop, imgsz, conf, device)
                continue

            with Timer(device) as t:
                infer(model, img, imgsz, conf, device)
            t_dense = t.ms
            with Timer(device) as t:
                infer(model, crop, imgsz, conf, device)
            t_sparse = t.ms

            s_dense += t_dense
            s_sparse += t_sparse
            s_sens += t_sens
            s_serial += t_sens + t_sparse
            s_pipe += max(t_sens, t_sparse)
            s_n += 1
            s_active += int(active)

        if s_n == 0:
            continue
        per_seq.append({
            "model": name, "seq": seq, "frames": s_n,
            "active_%": s_active / s_n * 100,
            "dense_ms": s_dense / s_n, "sparse_inf_ms": s_sparse / s_n,
            "sensing_ms": s_sens / s_n,
            "spd_inf": s_dense / s_sparse if s_sparse else 0.0,
            "spd_serial": s_dense / s_serial if s_serial else 0.0,
            "spd_pipe": s_dense / s_pipe if s_pipe else 0.0,
        })
        for k, v in (("dense", s_dense), ("sparse_inf", s_sparse), ("sensing", s_sens),
                     ("serial", s_serial), ("pipe", s_pipe), ("n", s_n), ("active", s_active)):
            tot[k] += v

    agg = {
        "model": name, "seq": "ALL", "frames": tot["n"],
        "active_%": tot["active"] / max(1, tot["n"]) * 100,
        "dense_ms": tot["dense"] / max(1, tot["n"]),
        "sparse_inf_ms": tot["sparse_inf"] / max(1, tot["n"]),
        "sensing_ms": tot["sensing"] / max(1, tot["n"]),
        "spd_inf": tot["dense"] / tot["sparse_inf"] if tot["sparse_inf"] else 0.0,
        "spd_serial": tot["dense"] / tot["serial"] if tot["serial"] else 0.0,
        "spd_pipe": tot["dense"] / tot["pipe"] if tot["pipe"] else 0.0,
    }
    return per_seq, agg


def main(args):
    import numpy as _np
    _np.random.seed(0)
    cv2.setRNGSeed(0)
    device = get_device()
    all_seqs = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    seqs = all_seqs[7:] if args.split == "test" else all_seqs
    print(f"[36] dataset-wide efficiency | device={device} | imgsz={args.imgsz} "
          f"| {len(seqs)} seqs | models={args.models}")
    print("     Speedups are ratio-of-totals (A1); dense & sparse share imgsz (A3); "
          "sensing included (A6).")

    rows, aggs = [], []
    for name in args.models:
        per_seq, agg = run_model(name, seqs, args.imgsz, args.conf,
                                 args.max_frames, args.warmup, device)
        rows.extend(per_seq)
        aggs.append(agg)

    df = pd.DataFrame(rows + aggs)
    pd.set_option("display.width", 220)
    print("\n" + "=" * 100)
    print(f"DATASET-WIDE EFFICIENCY (KITTI {args.split}, device={device}, imgsz={args.imgsz})")
    print("=" * 100)
    show = df[df.seq == "ALL"] if not args.per_seq else df
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nColumns: spd_inf=inference-only (conditional) | spd_serial=end-to-end "
          "sensing+inf | spd_pipe=end-to-end max(sensing,inf).")

    out = Path("results/03_Efficiency_Logs/table_dataset_efficiency.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Prefix a provenance header line so the operating point (tau, vos_active,
    # imgsz, git, torch, ultralytics) is auditable per CSV.
    from retigate import RetinaCore
    from retigate.utils.provenance import git_hash
    import torch
    stamp = RetinaCore.golden_baseline().stamp()
    prov = {**stamp, "git": git_hash("."), "imgsz": args.imgsz,
            "device": str(device), "split": args.split,
            "models": ",".join(args.models),
            "torch": torch.__version__}
    with open(out, "w") as f:
        f.write("# " + ", ".join(f"{k}={v}" for k, v in prov.items()) + "\n")
    df.to_csv(out, index=False, mode="a")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo11m"],
                    choices=["yolo11n", "yolo11m", "rtdetr-l"])
    ap.add_argument("--split", choices=["test", "all"], default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--per-seq", action="store_true", help="print every sequence row")
    main(ap.parse_args())
