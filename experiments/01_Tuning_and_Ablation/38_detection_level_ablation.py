#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/38_detection_level_ablation.py

Tier-2 / PH5z blocker:
Detection-level ablation must report final detection metrics, not sparsity only.

This script evaluates stage ablations on KITTI with matched detector input tensor:
  - full: DoG + temporal + global inhibition                (v2.0 shipped)
  - no_global: full minus global inhibition                 (isolates GInh contribution)
  - tau_0.05 / tau_0.20: full at alternate thresholds       (sensitivity)
  - dog_temporal: stabilized DoG+temporal baseline (no GInh, external baseline)

Note: no_sac and no_vos are omitted in v2.0. SAC is deleted from the shipped
core, and VOS is inactive when state_warp=False (paper default) - both would
produce byte-identical rows to `full`. The A2 refutation of state_warp is
reported separately in Section 4; the SAC deletion is reported in Section 5.

For each variant, report:
  - mAP@0.5 dense vs sparse and retention
  - GT containment recall
  - mean ROI area
  - mean sensing time (retina + ROI extraction)
  - mean sparse detector time
  - mean end-to-end time (sensing + sparse detector)
  - effective speedup (dense detector total / sparse end-to-end total)

Usage:
  python experiments/01_Tuning_and_Ablation/38_detection_level_ablation.py
  python .../38_detection_level_ablation.py --split test --max-frames 120 --eval-stride 3
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[2]))
from retigate import RetinaCore
from retigate.baselines.stabilized import DoGTemporalBaseline
from retigate.metrics import DetectionEvaluator
from retigate.utils.roi_estimators import roi_from_active_mask

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
LBL_DIR = DATA_ROOT / "label_02"

YOLO_TO_KITTI = {0: 1, 1: 2, 2: 0, 5: 0, 7: 0}
LABEL_MAPPING = {
    "Car": 0, "Van": 0, "Truck": 0, "Tram": 0,
    "Pedestrian": 1, "Person_sitting": 1,
    "Cyclist": 2,
}
MODEL_CANDIDATES = [Path("models/yolo11m.pt"), Path("yolo11m.pt")]
MARGIN = 5


def parse_tracking_labels(label_path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(label_path, sep=" ", header=None)
        df = df[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        df = df[df["type"].isin(LABEL_MAPPING.keys())].copy()
        df["class_id"] = df["type"].map(LABEL_MAPPING)
        return df
    except Exception:
        return pd.DataFrame()


def process_yolo_results(res, offset=(0, 0)):
    if len(res.boxes) > 0:
        pred_boxes = res.boxes.xyxy.clone().cpu()
        pred_boxes[:, [0, 2]] += offset[0]
        pred_boxes[:, [1, 3]] += offset[1]

        pred_scores = res.boxes.conf.cpu()
        raw_labels = res.boxes.cls.cpu().tolist()
        mapped_labels = [YOLO_TO_KITTI.get(int(l), -1) for l in raw_labels]
        pred_labels = torch.tensor(mapped_labels, dtype=torch.int64)

        valid_idx = pred_labels != -1
        return pred_boxes[valid_idx], pred_scores[valid_idx], pred_labels[valid_idx]

    return torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.int64)


def contained(gt, roi, m=MARGIN):
    if roi is None:
        return False
    return (
        gt[0] >= roi[0] - m
        and gt[1] >= roi[1] - m
        and gt[2] <= roi[2] + m
        and gt[3] <= roi[3] + m
    )


def build_variant(name: str):
    # In v2.0 SAC is deleted and VOS is inactive when state_warp=False,
    # so "no_sac" and "no_vos" would be byte-identical to "full". They are
    # removed here; the meaningful ablation surface is DoG/temporal/global.
    if name == "full":
        r = RetinaCore.golden_baseline()
        r.threshold = 0.10
        return r
    if name == "no_global":
        r = RetinaCore.golden_baseline()
        r.threshold = 0.10
        r.use_global_inh = False
        return r
    if name == "tau_0.05":
        r = RetinaCore.golden_baseline()
        r.threshold = 0.05
        return r
    if name == "tau_0.20":
        r = RetinaCore.golden_baseline()
        r.threshold = 0.20
        return r
    if name == "dog_temporal":
        return DoGTemporalBaseline()
    raise ValueError(f"Unknown variant: {name}")


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model_path = next((str(p) for p in MODEL_CANDIDATES if p.exists()), "yolo11m.pt")
    model = YOLO(model_path).to(device)

    all_sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    if args.split == "test":
        sequences = all_sequences[7:]
    elif args.split == "val":
        sequences = all_sequences[:7]
    else:
        sequences = all_sequences

    variants = ["full", "no_global", "tau_0.05", "tau_0.20", "dog_temporal"]

    dense_eval = DetectionEvaluator()
    dense_ms_total = 0.0
    dense_frames = 0

    stats = {
        v: {
            "eval": DetectionEvaluator(),
            "tp": 0,
            "gt": 0,
            "areas": [],
            "sensing_ms": [],
            "sparse_ms": [],
            "e2e_total_ms": 0.0,
            "frames": 0,
        }
        for v in variants
    }
    expected_eval_frames = 0
    expected_gt_objects = 0

    print(
        f"[38] Detection-level ablation | split={args.split} | seqs={len(sequences)} | "
        f"warmup={args.warmup} | stride={args.eval_stride} | tau=0.10 | imgsz={args.imgsz}"
    )

    for seq in sequences:
        label_file = LBL_DIR / f"{seq}.txt"
        if not label_file.exists():
            continue
        gt_df = parse_tracking_labels(label_file)
        img_paths = sorted((IMG_DIR / seq).glob("*.png"))
        if args.max_frames > 0:
            img_paths = img_paths[:args.max_frames]

        state = {v: build_variant(v) for v in variants}

        for i, p in enumerate(tqdm(img_paths, desc=seq, leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            variant_roi = {}
            variant_sensing_ms = {}
            for v in variants:
                t0 = time.perf_counter()
                out = state[v].process_frame(gray)
                if args.roi_mode == "current" and args.pre_min_component_px == 0 and args.dilation == 35 and args.pad == 40 and hasattr(state[v], "get_roi_bbox"):
                    roi = state[v].get_roi_bbox(out, frame_shape=img.shape)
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
                variant_sensing_ms[v] = (time.perf_counter() - t0) * 1000.0
                variant_roi[v] = roi

            if i < args.warmup or i % args.eval_stride != 0:
                continue

            frame_gt = gt_df[gt_df["frame"] == i]
            if frame_gt.empty:
                continue

            expected_eval_frames += 1
            expected_gt_objects += len(frame_gt)

            gt_boxes = torch.tensor(frame_gt[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32).cpu()
            gt_labels = torch.tensor(frame_gt["class_id"].values, dtype=torch.int64).cpu()

            td0 = time.perf_counter()
            res_dense = model.predict(img, verbose=False, conf=args.conf, device=device, imgsz=args.imgsz)[0]
            dense_ms_total += (time.perf_counter() - td0) * 1000.0
            dense_frames += 1
            d_boxes, d_scores, d_labels = process_yolo_results(res_dense)
            dense_eval.update(d_boxes, d_scores, d_labels, gt_boxes, gt_labels)

            H, W = gray.shape
            for v in variants:
                roi = variant_roi[v]
                sensing_ms = variant_sensing_ms[v]

                if roi is None:
                    crop = img
                    offset = (0, 0)
                    area = 100.0
                else:
                    crop = img[roi[1]:roi[3], roi[0]:roi[2]]
                    offset = (roi[0], roi[1])
                    area = (roi[2] - roi[0]) * (roi[3] - roi[1]) / (W * H) * 100.0

                ts0 = time.perf_counter()
                res_sparse = model.predict(crop, verbose=False, conf=args.conf, device=device, imgsz=args.imgsz)[0]
                sparse_ms = (time.perf_counter() - ts0) * 1000.0
                s_boxes, s_scores, s_labels = process_yolo_results(res_sparse, offset=offset)
                stats[v]["eval"].update(s_boxes, s_scores, s_labels, gt_boxes, gt_labels)

                stats[v]["sensing_ms"].append(sensing_ms)
                stats[v]["sparse_ms"].append(sparse_ms)
                stats[v]["areas"].append(area)
                stats[v]["e2e_total_ms"] += sensing_ms + sparse_ms
                stats[v]["frames"] += 1

                for _, g in frame_gt.iterrows():
                    stats[v]["gt"] += 1
                    if contained([g.x1, g.y1, g.x2, g.y2], roi):
                        stats[v]["tp"] += 1

    if dense_frames != expected_eval_frames:
        raise RuntimeError(
            f"[38] Integrity check failed: dense_frames={dense_frames} "
            f"!= expected_eval_frames={expected_eval_frames}"
        )
    for v in variants:
        if stats[v]["frames"] != expected_eval_frames:
            raise RuntimeError(
                f"[38] Integrity check failed for {v}: frames={stats[v]['frames']} "
                f"!= expected={expected_eval_frames}"
            )
        if stats[v]["gt"] != expected_gt_objects:
            raise RuntimeError(
                f"[38] Integrity check failed for {v}: gt_objects={stats[v]['gt']} "
                f"!= expected={expected_gt_objects}"
            )

    print(
        f"[38] Integrity: evaluated_frames={expected_eval_frames}, "
        f"evaluated_gt_objects={expected_gt_objects}, variants={variants}"
    )

    dense_map = dense_eval.compute().get("map_50", 0.0) * 100.0
    dense_mean_ms = dense_ms_total / max(1, dense_frames)

    rows = []
    for v in variants:
        sparse_map = stats[v]["eval"].compute().get("map_50", 0.0) * 100.0
        retention = (sparse_map / dense_map * 100.0) if dense_map > 0 else 0.0
        recall = stats[v]["tp"] / max(1, stats[v]["gt"]) * 100.0
        mean_area = float(np.mean(stats[v]["areas"])) if stats[v]["areas"] else 100.0
        mean_sensing = float(np.mean(stats[v]["sensing_ms"])) if stats[v]["sensing_ms"] else 0.0
        mean_sparse = float(np.mean(stats[v]["sparse_ms"])) if stats[v]["sparse_ms"] else 0.0
        mean_e2e = stats[v]["e2e_total_ms"] / max(1, stats[v]["frames"])
        speedup = (dense_ms_total / stats[v]["e2e_total_ms"]) if stats[v]["e2e_total_ms"] > 0 else 0.0

        rows.append(
            {
                "variant": v,
                "dense_map50_%": dense_map,
                "sparse_map50_%": sparse_map,
                "map_retention_%": retention,
                "containment_recall_%": recall,
                "mean_roi_area_%": mean_area,
                "dense_mean_det_ms": dense_mean_ms,
                "mean_sensing_ms": mean_sensing,
                "mean_sparse_det_ms": mean_sparse,
                "mean_e2e_ms": mean_e2e,
                "effective_speedup_x": speedup,
                "frames_eval": stats[v]["frames"],
                "gt_objects": stats[v]["gt"],
            }
        )

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 240)
    print("\n" + "=" * 110)
    print("DETECTION-LEVEL ABLATION (KITTI)")
    print("=" * 110)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "table_detection_level_ablation.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--eval-stride", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=1248)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--roi-mode", choices=["current", "largest", "percentile", "topk_union"], default="current")
    ap.add_argument("--dilation", type=int, default=35)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--pre-min-component-px", type=int, default=0)
    ap.add_argument("--q-low", type=float, default=5.0)
    ap.add_argument("--q-high", type=float, default=95.0)
    ap.add_argument("--top-k", type=int, default=3)
    main(ap.parse_args())
