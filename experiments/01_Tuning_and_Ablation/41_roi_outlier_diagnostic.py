#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/41_roi_outlier_diagnostic.py

Read-only diagnostic for ROI outlier sensitivity in the current RetiGate pipeline.

Per evaluated frame, logs:
- current ROI area (%) from RetinaCore.get_roi_bbox
- largest-component ROI area (%) after 35x35 dilation
- percentile ROI area (%) using active pixel quantiles (5th-95th by default)
- component count and component mass concentration statistics

This tests whether large current ROIs are driven by sparse outliers merged by dilation,
or by genuinely diffuse motion masks.

Usage:
  python experiments/01_Tuning_and_Ablation/41_roi_outlier_diagnostic.py
  python .../41_roi_outlier_diagnostic.py --split test --max-frames 120 --eval-stride 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[2]))
from retigate import RetinaCore

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"


def area_pct(box, w, h):
    if box is None:
        return 100.0
    return (box[2] - box[0]) * (box[3] - box[1]) / (w * h) * 100.0


def bbox_from_component(stat_row, pad, w, h):
    x, y, bw, bh = int(stat_row[cv2.CC_STAT_LEFT]), int(stat_row[cv2.CC_STAT_TOP]), int(stat_row[cv2.CC_STAT_WIDTH]), int(stat_row[cv2.CC_STAT_HEIGHT])
    return (max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad))


def percentile_box(mask_u8, q_low, q_high, pad, w, h):
    ys, xs = np.where(mask_u8 > 0)
    if xs.size == 0:
        return None
    x1 = int(np.floor(np.percentile(xs, q_low)))
    x2 = int(np.ceil(np.percentile(xs, q_high)))
    y1 = int(np.floor(np.percentile(ys, q_low)))
    y2 = int(np.ceil(np.percentile(ys, q_high)))
    if x2 <= x1:
        x2 = min(w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(h - 1, y1 + 1)
    return (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))


def run(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)

    all_sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    if args.split == "test":
        seqs = all_sequences[7:]
    elif args.split == "val":
        seqs = all_sequences[:7]
    else:
        seqs = all_sequences

    retina = RetinaCore.golden_baseline()
    retina.threshold = args.tau
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (args.dilation, args.dilation))

    rows = []
    for seq in seqs:
        paths = sorted((IMG_DIR / seq).glob("*.png"))
        if args.max_frames > 0:
            paths = paths[:args.max_frames]
        retina.reset_memory()

        for i, p in enumerate(tqdm(paths, desc=seq, leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            out = retina.process_frame(gray)

            if i < args.warmup or i % args.eval_stride != 0:
                continue

            h, w = gray.shape
            active = out["active_mask"].astype(np.uint8)
            dil = cv2.dilate(active * 255, kernel, iterations=1)

            # Current estimator used by the paper/code path.
            current_box = retina.get_roi_bbox(out, frame_shape=img.shape)
            current_area = area_pct(current_box, w, h)

            # Component stats on the dilated mask.
            num_labels, _, stats, _ = cv2.connectedComponentsWithStats((dil > 0).astype(np.uint8), connectivity=8)
            comp_areas = []
            comp_boxes = []
            for li in range(1, num_labels):
                a = int(stats[li, cv2.CC_STAT_AREA])
                if a < args.min_component_px:
                    continue
                comp_areas.append(a)
                comp_boxes.append(bbox_from_component(stats[li], args.pad, w, h))

            comp_count = len(comp_areas)
            if comp_count > 0:
                largest_idx = int(np.argmax(comp_areas))
                largest_box = comp_boxes[largest_idx]
                largest_area = area_pct(largest_box, w, h)
                total_mass = float(sum(comp_areas))
                sorted_areas = sorted(comp_areas, reverse=True)
                top1_share = (sorted_areas[0] / total_mass) * 100.0
                top3_share = (sum(sorted_areas[:3]) / total_mass) * 100.0
                top5_mass = ";".join(str(x) for x in sorted_areas[:5])
            else:
                largest_area = 100.0
                top1_share = 0.0
                top3_share = 0.0
                top5_mass = ""

            pbox = percentile_box(dil, args.q_low, args.q_high, args.pad, w, h)
            pbox_area = area_pct(pbox, w, h)

            rows.append(
                {
                    "sequence": seq,
                    "frame": i,
                    "current_roi_area_%": current_area,
                    "largest_component_area_%": largest_area,
                    "percentile_box_area_%": pbox_area,
                    "component_count": comp_count,
                    "top1_mass_share_%": top1_share,
                    "top3_mass_share_%": top3_share,
                    "active_pixels": int(active.sum()),
                    "dilated_active_pixels": int((dil > 0).sum()),
                    "top5_component_masses": top5_mass,
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("[41] No evaluated frames produced. Check split, warmup, eval-stride, and dataset.")

    summary = {
        "frames": int(len(df)),
        "mean_current_area_%": float(df["current_roi_area_%"].mean()),
        "mean_largest_component_area_%": float(df["largest_component_area_%"].mean()),
        "mean_percentile_box_area_%": float(df["percentile_box_area_%"].mean()),
        "median_current_area_%": float(df["current_roi_area_%"].median()),
        "median_largest_component_area_%": float(df["largest_component_area_%"].median()),
        "median_percentile_box_area_%": float(df["percentile_box_area_%"].median()),
        "mean_component_count": float(df["component_count"].mean()),
        "mean_top1_mass_share_%": float(df["top1_mass_share_%"].mean()),
        "mean_top3_mass_share_%": float(df["top3_mass_share_%"].mean()),
    }

    sum_df = pd.DataFrame([summary])

    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_frames = out_dir / "table_roi_outlier_diagnostic_frames.csv"
    out_summary = out_dir / "table_roi_outlier_diagnostic_summary.csv"
    df.to_csv(out_frames, index=False)
    sum_df.to_csv(out_summary, index=False)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 110)
    print("ROI OUTLIER DIAGNOSTIC SUMMARY")
    print("=" * 110)
    print(sum_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nSaved -> {out_frames}")
    print(f"Saved -> {out_summary}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--eval-stride", type=int, default=10)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--dilation", type=int, default=35)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--q-low", type=float, default=5.0)
    ap.add_argument("--q-high", type=float, default=95.0)
    ap.add_argument("--min-component-px", type=int, default=200)
    run(ap.parse_args())
