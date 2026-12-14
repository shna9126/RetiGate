#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/40_gate_cost_downsample_sweep.py

Emergency T0-6: reconcile gate latency and test a constant-cost sensing path.

We benchmark RetiGate sensing at multiple image scales while keeping evaluation
on the original frame grid:
  - scale=1.00 (reference)
  - scale=0.50
  - scale=0.25

For each scale we report:
  - mean sensing latency (ms): resize + retina process + mask upsample + ROI
  - containment recall (%)
  - mean ROI area (%)
  - recall delta vs scale=1.00
  - evaluated frame/object counts for integrity

Usage:
  python experiments/01_Tuning_and_Ablation/40_gate_cost_downsample_sweep.py
  python .../40_gate_cost_downsample_sweep.py --split test --max-frames 120 --eval-stride 10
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
from retigate.utils.roi_estimators import roi_from_active_mask

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
LBL_DIR = DATA_ROOT / "label_02"
GT_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist"]
MARGIN = 5


def parse_labels(p: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(p, sep=" ", header=None)[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        return df[df["type"].isin(GT_CLASSES)]
    except Exception:
        return pd.DataFrame()


def contained(gt, roi, m=MARGIN):
    if roi is None:
        return False
    return (gt[0] >= roi[0] - m and gt[1] >= roi[1] - m and gt[2] <= roi[2] + m and gt[3] <= roi[3] + m)


def ensure_size_for_orb(gray):
    h, w = gray.shape
    if h >= 64 and w >= 64:
        return gray, 1.0
    factor = max(64.0 / h, 64.0 / w)
    out = cv2.resize(gray, (max(64, int(round(w * factor))), max(64, int(round(h * factor)))), interpolation=cv2.INTER_LINEAR)
    return out, factor


def run_scale(seqs, scale, max_frames, warmup, eval_stride, roi_cfg):
    retina = RetinaCore.golden_baseline()
    retina.threshold = 0.10

    tp = 0
    gt = 0
    areas = []
    sensing_ms = []
    eval_frames = 0

    for seq in seqs:
        lf = LBL_DIR / f"{seq}.txt"
        if not lf.exists():
            continue
        gt_df = parse_labels(lf)
        paths = sorted((IMG_DIR / seq).glob("*.png"))
        if max_frames > 0:
            paths = paths[:max_frames]
        retina.reset_memory()

        for i, p in enumerate(tqdm(paths, desc=f"scale={scale:.2f} {seq}", leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            t0 = time.perf_counter()
            if scale < 0.999:
                ds = cv2.resize(gray, (max(1, int(round(W * scale))), max(1, int(round(H * scale)))), interpolation=cv2.INTER_AREA)
                ds_for_orb, _ = ensure_size_for_orb(ds)
                out = retina.process_frame(ds_for_orb)
                up_mask = cv2.resize(out["active_mask"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                roi = roi_from_active_mask(
                    up_mask,
                    img.shape,
                    mode=roi_cfg["mode"],
                    dilation=roi_cfg["dilation"],
                    pad=roi_cfg["pad"],
                    max_area_frac=roi_cfg["max_area_frac"],
                    pre_min_component_px=roi_cfg["pre_min_component_px"],
                    q_low=roi_cfg["q_low"],
                    q_high=roi_cfg["q_high"],
                    top_k=roi_cfg["top_k"],
                )
            else:
                out = retina.process_frame(gray)
                if roi_cfg["mode"] == "current" and roi_cfg["pre_min_component_px"] == 0 and roi_cfg["dilation"] == 35 and roi_cfg["pad"] == 40:
                    roi = retina.get_roi_bbox(out, frame_shape=img.shape)
                else:
                    roi = roi_from_active_mask(
                        out["active_mask"],
                        img.shape,
                        mode=roi_cfg["mode"],
                        dilation=roi_cfg["dilation"],
                        pad=roi_cfg["pad"],
                        max_area_frac=roi_cfg["max_area_frac"],
                        pre_min_component_px=roi_cfg["pre_min_component_px"],
                        q_low=roi_cfg["q_low"],
                        q_high=roi_cfg["q_high"],
                        top_k=roi_cfg["top_k"],
                    )
            sensing_ms.append((time.perf_counter() - t0) * 1000.0)

            if i < warmup or i % eval_stride != 0:
                continue

            frame_gt = gt_df[gt_df["frame"] == i]
            if frame_gt.empty:
                continue

            eval_frames += 1
            if roi is None:
                areas.append(100.0)
            else:
                areas.append((roi[2] - roi[0]) * (roi[3] - roi[1]) / (W * H) * 100.0)

            for _, g in frame_gt.iterrows():
                gt += 1
                if contained([g.x1, g.y1, g.x2, g.y2], roi):
                    tp += 1

    recall = tp / max(1, gt) * 100.0
    return {
        "scale": scale,
        "mean_sensing_ms": float(np.mean(sensing_ms)) if sensing_ms else 0.0,
        "containment_recall_%": recall,
        "mean_roi_area_%": float(np.mean(areas)) if areas else 100.0,
        "evaluated_frames": eval_frames,
        "gt_objects": gt,
    }


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)

    all_sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    if args.split == "test":
        seqs = all_sequences[7:]
    elif args.split == "val":
        seqs = all_sequences[:7]
    else:
        seqs = all_sequences

    scales = [float(s) for s in args.scales]
    roi_cfg = {
        "mode": args.roi_mode,
        "dilation": args.dilation,
        "pad": args.pad,
        "max_area_frac": args.max_area_frac,
        "pre_min_component_px": args.pre_min_component_px,
        "q_low": args.q_low,
        "q_high": args.q_high,
        "top_k": args.top_k,
    }
    rows = []
    for s in scales:
        rows.append(run_scale(seqs, s, args.max_frames, args.warmup, args.eval_stride, roi_cfg))

    df = pd.DataFrame(rows).sort_values("scale", ascending=False).reset_index(drop=True)
    if df.empty:
        raise RuntimeError("[40] No rows produced; check dataset paths and split selection.")

    # Integrity: all scale variants must be evaluated on the same GT object set.
    expected_gt = int(df.iloc[0]["gt_objects"])
    expected_frames = int(df.iloc[0]["evaluated_frames"])
    for _, r in df.iterrows():
        if int(r["gt_objects"]) != expected_gt or int(r["evaluated_frames"]) != expected_frames:
            raise RuntimeError(
                "[40] Integrity check failed: mismatched evaluated set across scales "
                f"(scale={r['scale']}, gt={int(r['gt_objects'])}, frames={int(r['evaluated_frames'])}, "
                f"expected_gt={expected_gt}, expected_frames={expected_frames})."
            )

    base_recall = float(df[df["scale"] == 1.0]["containment_recall_%"].iloc[0]) if (df["scale"] == 1.0).any() else float(df.iloc[0]["containment_recall_%"])
    df["recall_delta_vs_1.0_pp"] = df["containment_recall_%"] - base_recall

    pd.set_option("display.width", 200)
    print("\n" + "=" * 96)
    print("GATE-COST DOWNSAMPLE SWEEP (RetiGate sensing only)")
    print("=" * 96)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    out = Path("results/04_Ablations/table_gate_cost_downsample_sweep.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--eval-stride", type=int, default=10)
    ap.add_argument("--scales", nargs="+", default=["1.0", "0.5", "0.25"])
    ap.add_argument("--roi-mode", choices=["current", "largest", "percentile", "topk_union"], default="current")
    ap.add_argument("--dilation", type=int, default=35)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--pre-min-component-px", type=int, default=0)
    ap.add_argument("--q-low", type=float, default=5.0)
    ap.add_argument("--q-high", type=float, default=95.0)
    ap.add_argument("--top-k", type=int, default=3)
    main(ap.parse_args())
