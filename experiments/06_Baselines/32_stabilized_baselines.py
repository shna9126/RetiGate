#!/usr/bin/env python3
"""
experiments/06_Baselines/32_stabilized_baselines.py

WACV Round-2 (Rev. PH5z: fair baselines must receive the same ORB/RANSAC
ego-motion compensation as RetiGate). Compares, on KITTI Tracking:

  raw MOG2 / raw FrameDiff            (unstabilized, as in the submitted paper)
  VOS+MOG2 / VOS+FrameDiff            (same stabilization RetiGate uses)
  Stabilized DoG+Temporal            (RetiGate minus SAC tail & global inhib.)
  RetiGate (full)

For every method the SAME ROI extraction (35x35 dilation, 40px pad, area cap)
is applied to its active mask, so differences reflect the sensing stage only.
Metrics: pixel sparsity, GT-Containment Recall, mean/median ROI area, latency.

Usage:
  python experiments/06_Baselines/32_stabilized_baselines.py
  python experiments/06_Baselines/32_stabilized_baselines.py --split all --max-frames 200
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
from retigate.baselines.mog2 import MOG2Baseline
from retigate.baselines.frame_diff import FrameDiffBaseline
from retigate.baselines.stabilized import StabilizedBaseline, DoGTemporalBaseline
from retigate.utils.roi_estimators import roi_from_active_mask
from retigate.utils.provenance import git_hash

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
LBL_DIR = DATA_ROOT / "label_02"
GT_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist"]
MARGIN = 5

# Shared ROI extractor (identical geometry for every method -> fair comparison).
_ROI = RetinaCore.golden_baseline()


def parse_labels(p: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(p, sep=" ", header=None)[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        return df[df["type"].isin(GT_CLASSES)]
    except Exception:
        return pd.DataFrame()


def contained(gt, roi, margin=MARGIN):
    if roi is None:
        return False
    return (gt[0] >= roi[0] - margin and gt[1] >= roi[1] - margin
            and gt[2] <= roi[2] + margin and gt[3] <= roi[3] + margin)


def make_methods():
    reti = RetinaCore.golden_baseline()
    reti.threshold = 0.10  # paper Table 1 tau (matches golden_baseline default)
    return {
        "MOG2 (raw)": MOG2Baseline(),
        "MOG2 (VOS)": StabilizedBaseline(MOG2Baseline()),
        "FrameDiff (raw)": FrameDiffBaseline(),
        "FrameDiff (VOS)": StabilizedBaseline(FrameDiffBaseline()),
        "DoG+Temporal (VOS-implicit)": DoGTemporalBaseline(),
        "RetiGate (full)": reti,
    }


def reset_method(obj):
    if hasattr(obj, "reset_memory"):
        obj.reset_memory()
    elif hasattr(obj, "reset"):
        obj.reset()
    elif hasattr(obj, "prev_gray"):
        obj.prev_gray = None


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)
    sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    seqs = sequences[7:] if args.split == "test" else sequences
    methods = make_methods()
    acc = {m: dict(tp=0, gt=0, spars=[], areas=[], times=[], fallbacks=0,
                   frames_with_roi=0, contours=[]) for m in methods}
    expected_eval_frames = 0
    expected_gt_objects = 0

    for seq in seqs:
        lf = LBL_DIR / f"{seq}.txt"
        if not lf.exists():
            continue
        gt_df = parse_labels(lf)
        paths = sorted((IMG_DIR / seq).glob("*.png"))
        if args.max_frames:
            paths = paths[: args.max_frames]
        methods = make_methods()  # fresh temporal state per sequence
        for i, p in enumerate(tqdm(paths, desc=seq, leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            fg = gt_df[gt_df["frame"] == i]
            evaluated = i >= args.warmup
            if evaluated:
                expected_eval_frames += 1
                expected_gt_objects += len(fg)
            for name, obj in methods.items():
                t0 = time.perf_counter()
                out = obj.process_frame(gray)
                if args.roi_mode == "current" and args.pre_min_component_px == 0 and args.dilation == 35 and args.pad == 40:
                    roi, diag = _ROI.get_roi_bbox_with_diag(out, frame_shape=img.shape)
                else:
                    roi = roi_from_active_mask(
                        out["active_mask"],
                        img.shape,
                        mode=args.roi_mode,
                        dilation=args.dilation,
                        pad=args.pad,
                        max_area_frac=args.max_area_frac,
                        pre_min_component_px=args.pre_min_component_px,
                        q_low=args.q_low,
                        q_high=args.q_high,
                        top_k=args.top_k,
                    )
                    diag = {"fallback_hit": False, "n_contours": np.nan}
                acc[name]["times"].append((time.perf_counter() - t0) * 1000)
                if i < args.warmup:
                    continue
                acc[name]["spars"].append(float(out.get("sparsity", np.nan)))
                H, W = gray.shape
                a = 100.0 if roi is None else (roi[2]-roi[0])*(roi[3]-roi[1])/(W*H)*100
                acc[name]["areas"].append(a)
                if roi is not None:
                    acc[name]["frames_with_roi"] += 1
                    if diag.get("fallback_hit"):
                        acc[name]["fallbacks"] += 1
                if not np.isnan(diag.get("n_contours", np.nan)):
                    acc[name]["contours"].append(int(diag.get("n_contours", 0)))
                if fg.empty:
                    continue
                for _, g in fg.iterrows():
                    acc[name]["gt"] += 1
                    if contained([g.x1, g.y1, g.x2, g.y2], roi):
                        acc[name]["tp"] += 1

    for name, a in acc.items():
        if a["gt"] != expected_gt_objects:
            raise RuntimeError(
                f"[32] Integrity check failed for {name}: gt_objects={a['gt']} "
                f"!= expected={expected_gt_objects}"
            )
    print(
        f"[32] Integrity: evaluated_frames={expected_eval_frames}, "
        f"evaluated_gt_objects={expected_gt_objects}, methods={list(methods.keys())}"
    )

    rows = []
    for name, a in acc.items():
        gt = max(1, a["gt"])
        rows.append({
            "Method": name,
            "Sparsity (%)": float(np.nanmean(a["spars"]) * 100) if a["spars"] else np.nan,
            "Containment Recall (%)": a["tp"] / gt * 100,
            "Mean ROI area (%)": float(np.mean(a["areas"])) if a["areas"] else 100.0,
            "Median ROI area (%)": float(np.median(a["areas"])) if a["areas"] else 100.0,
            "Area p95 (%)": float(np.percentile(a["areas"], 95)) if a["areas"] else 100.0,
            "Fallback hit rate (%)": a["fallbacks"] / max(1, a["frames_with_roi"]) * 100,
            "Median contours": float(np.median(a["contours"])) if a["contours"] else np.nan,
            "Latency (ms)": float(np.mean(a["times"])) if a["times"] else 0.0,
        })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 92)
    print(f"STABILIZED BASELINES vs RETIGATE — KITTI {args.split} split")
    print("=" * 92)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    out = Path("results/05_Baselines/table_stabilized_baselines.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    stamp = RetinaCore.golden_baseline().stamp()
    prov = {**stamp, "git": git_hash(Path(".")), "split": args.split,
            "seqs": ",".join(seqs), "roi_mode": args.roi_mode}
    with open(out, "w") as f:
        f.write("# " + ", ".join(f"{k}={v}" for k, v in prov.items()) + "\n")
    df.to_csv(out, index=False, mode="a")
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "all"], default="test")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--roi-mode", choices=["current", "largest", "percentile", "topk_union"], default="current")
    ap.add_argument("--dilation", type=int, default=35)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--pre-min-component-px", type=int, default=0)
    ap.add_argument("--q-low", type=float, default=5.0)
    ap.add_argument("--q-high", type=float, default=95.0)
    ap.add_argument("--top-k", type=int, default=3)
    main(ap.parse_args())
