"""Dense-detector latency reference for Fig 4 / efficiency table.

Times ``ultralytics.YOLO(weights).predict`` on a KITTI frame sequence at a
fixed ``imgsz``, reporting perf_counter mean/median/p95 latency plus
CUDA-event timings when available. The number this produces is the
"dense detector reference" the paper compares RetiGate's gate against.

Provenance stamped into the CSV header: device, precision, imgsz,
model checkpoint sha256, torch/ultralytics versions, git hash.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "nogit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11m.pt",
                    help="Path to detector weights (default: repo-root yolo11m.pt)")
    ap.add_argument("--seq", default="0007")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="Detector input size (paper Table 1 default: 640)")
    ap.add_argument("--n-frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--device", default=None,
                    help="'cpu', 'cuda:0', etc. Default: cuda if available else cpu.")
    ap.add_argument("--half", action="store_true",
                    help="Run FP16 inference (only on CUDA).")
    ap.add_argument("--out-csv", default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    import cv2
    import torch
    from ultralytics import YOLO
    import ultralytics

    weights_path = (REPO_ROOT / args.weights) if not Path(args.weights).is_absolute() \
        else Path(args.weights)
    if not weights_path.exists():
        print(f"Error: weights not found at {weights_path}", file=sys.stderr)
        return 1
    seq_dir = REPO_ROOT / "data" / "kitti" / "data_tracking_image" / "image_02" / args.seq
    img_paths = sorted(seq_dir.glob("*.png"))[: args.n_frames + args.warmup]
    if not img_paths:
        print(f"Error: no frames in {seq_dir}", file=sys.stderr)
        return 1

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda")
    if args.half and not use_cuda:
        print("Warning: --half ignored on non-CUDA device", file=sys.stderr)
        args.half = False

    model = YOLO(str(weights_path))
    model.to(device)
    if args.half:
        model.model.half()

    device_name = (torch.cuda.get_device_name(0) if use_cuda
                   else "CPU")
    stamp = {
        "device": device_name,
        "torch_device": device,
        "imgsz": args.imgsz,
        "precision": "fp16" if args.half else "fp32",
        "weights": weights_path.name,
        "weights_sha256_12": sha256_file(weights_path),
        "seq": args.seq,
        "n_frames_timed": args.n_frames,
        "warmup": args.warmup,
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "git": git_hash(),
    }

    print(f"device       = {device_name} ({device})")
    print(f"weights      = {weights_path.name} (sha256[:12]={stamp['weights_sha256_12']})")
    print(f"imgsz={args.imgsz}   precision={stamp['precision']}   "
          f"seq={args.seq}   frames={len(img_paths)} (warmup {args.warmup})")

    out_csv = Path(args.out_csv) if args.out_csv else (
        REPO_ROOT / "results" / "03_Efficiency_Logs"
        / f"30b_dense_reference_seq{args.seq}_"
          f"imgsz{args.imgsz}_{stamp['precision']}_"
          f"{'cuda' if use_cuda else 'cpu'}.csv"
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    per_frame_ms: list[float] = []
    per_frame_cuda_ms: list[float] = []

    for i, p in enumerate(img_paths):
        img = cv2.imread(str(p))
        if img is None:
            continue

        # perf_counter (wall clock) around the ultralytics predict call.
        predict_kwargs = {"imgsz": args.imgsz, "device": device, "verbose": False}
        if args.half:
            predict_kwargs["half"] = True
        t0 = time.perf_counter()
        _ = model.predict(img, **predict_kwargs)
        if use_cuda:
            torch.cuda.synchronize()
        t_wall = (time.perf_counter() - t0) * 1000.0

        # CUDA event timing when applicable.
        t_cuda = float("nan")
        if use_cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _ = model.predict(img, **predict_kwargs)
            end.record()
            torch.cuda.synchronize()
            t_cuda = start.elapsed_time(end)

        if i >= args.warmup:
            per_frame_ms.append(t_wall)
            if use_cuda:
                per_frame_cuda_ms.append(t_cuda)

    arr = np.array(per_frame_ms)
    print()
    print("=" * 70)
    print(f"DENSE DETECTOR LATENCY  (perf_counter, "
          f"{stamp['device']}, imgsz={args.imgsz}, {stamp['precision']})")
    print("=" * 70)
    print(f"  n frames timed : {len(arr)}")
    print(f"  mean           : {arr.mean():7.3f} ms")
    print(f"  median         : {np.median(arr):7.3f} ms")
    print(f"  p95            : {np.percentile(arr, 95):7.3f} ms")
    print(f"  p99            : {np.percentile(arr, 99):7.3f} ms")
    print(f"  min / max      : {arr.min():7.3f} / {arr.max():7.3f} ms")
    if per_frame_cuda_ms:
        c = np.array(per_frame_cuda_ms)
        print("  --- CUDA events ---")
        print(f"  mean           : {c.mean():7.3f} ms")
        print(f"  median         : {np.median(c):7.3f} ms")
    print("=" * 70)

    with open(out_csv, "w", newline="") as f:
        f.write("# " + ", ".join(f"{k}={v}" for k, v in stamp.items()) + "\n")
        w = csv.writer(f)
        w.writerow(["frame_i", "t_wall_ms", "t_cuda_ms"])
        offset = args.warmup
        for i, tw in enumerate(per_frame_ms):
            tc = per_frame_cuda_ms[i] if per_frame_cuda_ms else ""
            w.writerow([offset + i, f"{tw:.4f}", tc if tc == "" else f"{tc:.4f}"])
    print(f"\nWrote {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
