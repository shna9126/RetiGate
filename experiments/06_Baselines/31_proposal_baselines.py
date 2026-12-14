#!/usr/bin/env python3
"""
experiments/06_Baselines/31_proposal_baselines.py

WACV Round-2 (Rev. xqjg major weakness #2; Rev. 1UWF major weakness #2):
Compare RetiGate against classical training-free region-proposal baselines
(EdgeBoxes, Selective Search) that naturally handle stationary objects.

Two comparison views per method:
  1. Single-box gating (fair vs RetiGate): union of top-K proposals -> one crop.
     Metric: GT-Containment Recall (IoG>=1.0, +/-5px) + mean ROI area %.
  2. Proposal set (standard [Hosang PAMI16]): top-K boxes.
     Metric: IoG>=0.5 recall (any proposal covers the GT) + latency.

Runs on KITTI Tracking test split (seq 0007-0020) by default.

Usage:
  python experiments/06_Baselines/31_proposal_baselines.py
  python experiments/06_Baselines/31_proposal_baselines.py --split all --max-boxes 30
  python experiments/06_Baselines/31_proposal_baselines.py --methods retigate edgeboxes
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
from retigate.baselines.proposals import EdgeBoxesProposer, SelectiveSearchProposer
from retigate.utils.roi_estimators import roi_from_active_mask

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
LBL_DIR = DATA_ROOT / "label_02"

GT_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist"]
MARGIN = 5


def parse_labels(label_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(label_path, sep=" ", header=None)
        df = df[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        return df[df["type"].isin(GT_CLASSES)]
    except Exception as e:
        print(f"  parse error {label_path}: {e}")
        return pd.DataFrame()


def contained(gt, roi, margin=MARGIN):
    """GT fully inside single ROI (IoG>=1.0 with tolerance)."""
    if roi is None:
        return False
    return (gt[0] >= roi[0] - margin and gt[1] >= roi[1] - margin
            and gt[2] <= roi[2] + margin and gt[3] <= roi[3] + margin)


def iog(gt, box):
    ix1, iy1 = max(gt[0], box[0]), max(gt[1], box[1])
    ix2, iy2 = min(gt[2], box[2]), min(gt[3], box[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = (gt[2] - gt[0]) * (gt[3] - gt[1])
    return inter / area if area > 0 else 0.0


def any_proposal_covers(gt, boxes, thr=0.5):
    return any(iog(gt, b) >= thr for b in boxes)


def area_pct(box, W, H):
    if box is None:
        return 100.0
    return (box[2] - box[0]) * (box[3] - box[1]) / (W * H) * 100.0


def build_methods(names, max_boxes):
    methods = {}
    if "retigate" in names:
        reti = RetinaCore.golden_baseline()
        reti.threshold = 0.10  # paper Table 1 tau (matches golden_baseline default)
        methods["RetiGate"] = ("retigate", reti)
    if "edgeboxes" in names:
        methods["EdgeBoxes"] = ("proposal", EdgeBoxesProposer(max_boxes=max_boxes))
    if "selectivesearch" in names:
        methods["SelectiveSearch"] = ("proposal", SelectiveSearchProposer(max_boxes=max_boxes))
    return methods


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)
    sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    if args.split == "test":
        seqs = sequences[7:]
    elif args.split == "val":
        seqs = sequences[:7]
    else:
        seqs = sequences

    methods = build_methods(args.methods, args.max_boxes)
    # Accumulators per method
    acc = {m: dict(contain_tp=0, set_tp=0, gt=0, areas=[], times=[]) for m in methods}
    expected_eval_frames = 0
    expected_gt_objects = 0

    for seq in seqs:
        label_file = LBL_DIR / f"{seq}.txt"
        if not label_file.exists():
            continue
        gt_df = parse_labels(label_file)
        img_paths = sorted((IMG_DIR / seq).glob("*.png"))
        if args.max_frames:
            img_paths = img_paths[: args.max_frames]

        # Fresh RetiGate temporal state per sequence
        for name, (kind, obj) in methods.items():
            if kind == "retigate":
                obj.reset_memory()

        for i, p in enumerate(tqdm(img_paths, desc=f"{seq}", leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            frame_gt = gt_df[gt_df["frame"] == i]

            # RetiGate must advance temporal memory on EVERY frame
            reti_gate = None
            if "RetiGate" in methods:
                _, robj = methods["RetiGate"]
                t0 = time.perf_counter()
                rout = robj.process_frame(gray)
                if args.roi_mode == "current" and args.pre_min_component_px == 0 and args.dilation == 35 and args.pad == 40:
                    reti_gate = robj.get_roi_bbox(rout, frame_shape=img.shape)
                else:
                    reti_gate = roi_from_active_mask(
                        rout["active_mask"],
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
                acc["RetiGate"]["times"].append((time.perf_counter() - t0) * 1000)

            # Stateless proposers (EdgeBoxes/SS) are costly; evaluate ALL methods
            # on a shared subsampled frame set (RetiGate memory still advances every
            # frame above, so its temporal state is unaffected). One eval condition
            # for every method keeps the GT denominator identical across methods.
            if i < args.warmup or i % args.eval_stride != 0 or frame_gt.empty:
                continue

            expected_eval_frames += 1
            expected_gt_objects += len(frame_gt)

            for name, (kind, obj) in methods.items():
                if kind == "retigate":
                    gate = reti_gate
                    proposals = [gate] if gate is not None else []
                else:
                    t0 = time.perf_counter()
                    proposals = obj.propose(img)
                    gate = obj.gating_box(img)
                    acc[name]["times"].append((time.perf_counter() - t0) * 1000)
                acc[name]["areas"].append(area_pct(gate, W, H))
                for _, g in frame_gt.iterrows():
                    gt = [g.x1, g.y1, g.x2, g.y2]
                    acc[name]["gt"] += 1
                    if contained(gt, gate):
                        acc[name]["contain_tp"] += 1
                    if any_proposal_covers(gt, proposals, thr=0.5):
                        acc[name]["set_tp"] += 1

    # Every method must be scored over identical evaluated GT objects.
    for name, a in acc.items():
        if a["gt"] != expected_gt_objects:
            raise RuntimeError(
                f"[31] Integrity check failed for {name}: gt_objects={a['gt']} "
                f"!= expected={expected_gt_objects}"
            )

    print(
        f"[31] Integrity: evaluated_frames={expected_eval_frames}, "
        f"evaluated_gt_objects={expected_gt_objects}, methods={list(methods.keys())}"
    )

    rows = []
    for name, a in acc.items():
        gt = max(1, a["gt"])
        rows.append({
            "Method": name,
            "Containment Recall (%)": a["contain_tp"] / gt * 100,
            "IoG>=0.5 Set Recall (%)": a["set_tp"] / gt * 100,
            "Mean gating area (%)": float(np.mean(a["areas"])) if a["areas"] else 100.0,
            "Median gating area (%)": float(np.median(a["areas"])) if a["areas"] else 100.0,
            "Mean latency (ms)": float(np.mean(a["times"])) if a["times"] else 0.0,
            "GT objects": a["gt"],
        })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 90)
    print(f"PROPOSAL BASELINES vs RETIGATE — KITTI {args.split} split "
          f"(max_boxes={args.max_boxes})")
    print("=" * 90)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    out = Path("results/05_Baselines/table_proposal_baselines.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--methods", nargs="+",
                    default=["retigate", "edgeboxes", "selectivesearch"])
    ap.add_argument("--max-boxes", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="cap frames per sequence (0 = all)")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--eval-stride", type=int, default=10,
                    help="evaluate metrics every Kth frame; RetiGate memory still "
                         "advances every frame so temporal state is unaffected")
    ap.add_argument("--roi-mode", choices=["current", "largest", "percentile", "topk_union"], default="current")
    ap.add_argument("--dilation", type=int, default=35)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--pre-min-component-px", type=int, default=0)
    ap.add_argument("--q-low", type=float, default=5.0)
    ap.add_argument("--q-high", type=float, default=95.0)
    ap.add_argument("--top-k", type=int, default=3)
    main(ap.parse_args())
