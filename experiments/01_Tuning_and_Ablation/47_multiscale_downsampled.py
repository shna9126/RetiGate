#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/47_multiscale_downsampled.py

Follow-up to E5 (script 46): if we compute the coarse-scale DoGs on a
downsampled pyramid instead of at full resolution, does the O(sigma)
sepFilter2D cost go away?

The trick: a Gaussian with sigma at 1/s resolution == a Gaussian with
sigma*s at full resolution (approximately, up to alias floor). So the
sigma=32 DoG at 480x120 is equivalent to a sigma=4 DoG at 1920x480,
and the sepFilter2D cost is O(sigma_at_that_resolution) which stays
small.

If this holds, E5's "multi-scale is expensive" verdict inverts and the
architectural recommendation flips to "add scales freely on a pyramid."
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
sys.path.append(str(Path(__file__).resolve().parent))
from retigate import RetinaCore  # noqa: F401
from _pilot_common import pilot_defaults, sequence_frame_paths, load_frame  # type: ignore

# Scales as in script 46.
SCALES_BANK = [(1.5, 4.0), (3.0, 8.0), (6.0, 16.0), (12.0, 32.0)]


def gauss_size(sigma: float) -> int:
    n = int(round(sigma * 7))
    if n < 3:
        n = 3
    if n % 2 == 0:
        n += 1
    return n


def dog_full_res(img: np.ndarray, sc: float, ss: float) -> np.ndarray:
    kc = cv2.getGaussianKernel(gauss_size(sc), sc)
    ks = cv2.getGaussianKernel(gauss_size(ss), ss)
    m_c = cv2.sepFilter2D(img, -1, kc, kc, borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(img, -1, ks, ks, borderType=cv2.BORDER_REFLECT)
    return m_c - m_s


def dog_pyramid(img: np.ndarray, sc: float, ss: float,
                downsample: int) -> np.ndarray:
    """DoG on a downsampled pyramid, upsampled back to full res.

    Effective sigma at full resolution ~= sigma_low * downsample.
    """
    if downsample <= 1:
        return dog_full_res(img, sc, ss)
    H, W = img.shape[:2]
    small = cv2.resize(img, (W // downsample, H // downsample),
                       interpolation=cv2.INTER_AREA)
    sc_lo = max(0.5, sc / downsample)
    ss_lo = max(0.5, ss / downsample)
    kc = cv2.getGaussianKernel(gauss_size(sc_lo), sc_lo)
    ks = cv2.getGaussianKernel(gauss_size(ss_lo), ss_lo)
    m_c = cv2.sepFilter2D(small, -1, kc, kc,
                          borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(small, -1, ks, ks,
                          borderType=cv2.BORDER_REFLECT)
    dog_small = m_c - m_s
    return cv2.resize(dog_small, (W, H), interpolation=cv2.INTER_LINEAR)


def time_config(gray_stream, scales_ds: list[tuple[float, float, int]],
                warmup: int) -> dict:
    """Measure per-frame DoG-bank cost for a set of (sc, ss, downsample)."""
    per_frame = []
    per_frame_by_scale = [[] for _ in scales_ds]
    for i, gray in enumerate(gray_stream):
        img = gray.astype(np.float32) / 255.0
        t_scales = []
        t0 = time.perf_counter()
        for j, (sc, ss, ds) in enumerate(scales_ds):
            tt0 = time.perf_counter()
            _dog = dog_pyramid(img, sc, ss, ds) if ds > 1 else dog_full_res(img, sc, ss)
            tt1 = time.perf_counter()
            t_scales.append((tt1 - tt0) * 1e3)
        t1 = time.perf_counter()
        if i >= warmup:
            per_frame.append((t1 - t0) * 1e3)
            for j, tj in enumerate(t_scales):
                per_frame_by_scale[j].append(tj)
    arr = np.array(per_frame)
    return {
        "p50_ms": float(np.median(arr)) if arr.size else float("nan"),
        "mean_ms": float(np.mean(arr)) if arr.size else float("nan"),
        "p95_ms": float(np.quantile(arr, 0.95)) if arr.size else float("nan"),
        "n_frames": int(arr.size),
        "per_scale_p50_ms": [float(np.median(np.array(t)))
                             for t in per_frame_by_scale],
    }


def gray_stream_from_pilot(dataset: str, seqs, max_frames, cap):
    total = 0
    for seq in seqs:
        paths = sequence_frame_paths(dataset, seq)
        if max_frames > 0:
            paths = paths[:max_frames]
        for p in paths:
            img = load_frame(p)
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            yield gray
            total += 1
            if cap and total >= cap:
                return


def build_configs(mode: str) -> list[tuple[float, float, int]]:
    if mode == "full_res":
        return [(sc, ss, 1) for sc, ss in SCALES_BANK]
    if mode == "pyramid":
        # Downsample factor per scale: keep effective sigma at ~4 at the
        # DoG resolution. So sigma=4 -> ds=1, sigma=8 -> ds=2,
        # sigma=16 -> ds=4, sigma=32 -> ds=8.
        return [
            (1.5, 4.0, 1),
            (3.0, 8.0, 2),
            (6.0, 16.0, 4),
            (12.0, 32.0, 8),
        ]
    raise ValueError(mode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti", "davis"], default="kitti")
    ap.add_argument("--max-frames-per-seq", type=int, default=100)
    ap.add_argument("--frame-cap", type=int, default=250,
                    help="Stop timing after this many frames total.")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cv2-threads", type=int, default=1)
    args = ap.parse_args()

    cv2.setNumThreads(args.cv2_threads)

    seqs, mf = pilot_defaults(args.dataset)
    if args.max_frames_per_seq > 0:
        mf = args.max_frames_per_seq

    # Snapshot the frames once, reuse across configs so both variants see
    # the same content (no I/O jitter in the delta).
    frames = list(tqdm(gray_stream_from_pilot(args.dataset, seqs, mf,
                                              args.frame_cap),
                       desc="load"))
    print(f"[47] cached frames: {len(frames)}  dataset={args.dataset}  "
          f"warmup={args.warmup}  cv2_threads={args.cv2_threads}")

    # Also time a single-scale reference for context.
    modes = {
        "single_scale_(1.5,4)":      [(1.5, 4.0, 1)],
        "full_res_4scale_bank":      build_configs("full_res"),
        "pyramid_4scale_bank":       build_configs("pyramid"),
    }

    rows = []
    for name, scales_ds in modes.items():
        r = time_config(iter(frames), scales_ds, args.warmup)
        r["config"] = name
        r["scales_ds"] = str(scales_ds)
        rows.append(r)

    df = pd.DataFrame(rows)
    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"table_multiscale_downsampled_cost_{args.dataset}.csv"
    df.to_csv(out_p, index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 88)
    print(f"E5 FOLLOW-UP  (dataset={args.dataset})  DoG bank per-frame time")
    print("=" * 88)
    print(df[["config", "p50_ms", "mean_ms", "p95_ms", "n_frames"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Per-scale breakdown for the two 4-scale configs.
    print("\n" + "=" * 88)
    print("PER-SCALE p50 ms  (index -> sigma_center,sigma_surround,ds)")
    print("=" * 88)
    for r in rows:
        if not r["per_scale_p50_ms"]:
            continue
        print(f"  {r['config']:32s}  {r['per_scale_p50_ms']}")

    full = next(r for r in rows if r["config"] == "full_res_4scale_bank")
    pyr = next(r for r in rows if r["config"] == "pyramid_4scale_bank")
    ratio = pyr["p50_ms"] / full["p50_ms"] if full["p50_ms"] else float("nan")

    print("\n" + "-" * 88)
    print(f"HEADLINE  full-res 4-scale bank: {full['p50_ms']:.3f} ms")
    print(f"          pyramid 4-scale bank:  {pyr['p50_ms']:.3f} ms  "
          f"({ratio*100:.1f}% of full-res)")
    print(f"          coarse-DoG cost collapses? "
          f"{'YES' if ratio < 0.35 else 'NO'}  "
          f"(threshold: pyramid < 35% of full-res)")

    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
