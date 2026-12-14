#!/usr/bin/env python3
"""
experiments/06_Baselines/37_multi_model_map.py

WACV Round-2 (P0-3, Rev. xqjg + 1UWF): the paper evaluates one detector (YOLO11m)
fully and RT-DETR-L on a SINGLE sequence. This evaluates detector-agnosticism
across multiple architectures over the full KITTI test split, and fixes the A3/A4
confound found in RetiGate_hardware.ipynb (evaluate_detector called model(crop)
with NO imgsz, so the sparse path silently used a smaller tensor -> the 3.14x and
the "115.9% foveal advantage" were partly a resolution effect, not gating).

Protocol (documented, one definition everywhere):
  * Dense: detector on the full frame.
  * Sparse: detector on the RetiGate ROI crop; predicted boxes are shifted back by
    the crop offset and scored against the SAME full-frame GT.
  * BOTH paths use the SAME --imgsz (resolution-matched control; fixes A3).
  * mAP@0.5 is class-agnostic (all labels 0), matching the gating-localization
    question "does the crop retain the detections?"; stated as such in the paper.
  * Retention = sparse_mAP / dense_mAP. Speedup = ratio of total latency (A1),
    dense and sparse at matched imgsz.

`roi_returned_%` (this script) vs `active_%` (36_dataset_efficiency.py):
  This script counts a frame as "roi_returned" iff `retina.get_roi_bbox`
  returns a non-None ROI. That is nearly always true (~99+%).
  36_dataset_efficiency.py counts a frame as "active_%" iff the returned ROI
  is strictly smaller than 95% of the frame - the compute-useful case. That
  is much lower (~30-40%). Both are correct under their own definition;
  they measure different quantities and must not be conflated in reporting.

Detectors available locally: yolo11n, yolo11m, rtdetr-l (weights in models/).

Usage (Colab T4 = update of RetiGate_hardware.ipynb detector-agnosticism cell):
  python experiments/06_Baselines/37_multi_model_map.py --models yolo11m rtdetr-l --imgsz 640
  python .../37_multi_model_map.py --models yolo11n yolo11m rtdetr-l --split test --imgsz 640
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
LBL_DIR = DATA_ROOT / "label_02"
GT_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist"]
TAU = 0.10


def get_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def parse_labels(p: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(p, sep=" ", header=None)[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        return df[df["type"].isin(GT_CLASSES)]
    except Exception:
        return pd.DataFrame()


def load_detector(name, device):
    from ultralytics import YOLO, RTDETR
    weights = {"yolo11n": "models/yolo11n.pt", "yolo11m": "models/yolo11m.pt",
               "rtdetr-l": "models/rtdetr-l.pt"}[name]
    model = (RTDETR if name.startswith("rtdetr") else YOLO)(weights)
    model.to(device)
    return model


def predict_boxes(model, img, imgsz, conf, device, offset=(0, 0)):
    import torch
    res = model.predict(img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    b = res.boxes
    if b is None or len(b) == 0:
        return (torch.zeros((0, 4)), torch.zeros(0))
    boxes = b.xyxy.detach().cpu().float().clone()
    ox, oy = offset
    if ox != 0 or oy != 0:
        boxes = boxes + torch.tensor([ox, oy, ox, oy], dtype=boxes.dtype)
    return boxes, b.conf.cpu().float()


def run_model(name, seqs, imgsz, conf, max_frames, warmup, device):
    import torch
    from torchmetrics.detection import MeanAveragePrecision
    model = load_detector(name, device)
    m_dense = MeanAveragePrecision(iou_type="bbox")
    m_sparse = MeanAveragePrecision(iou_type="bbox")
    tot_dense_t = tot_sparse_t = 0.0
    n = active = 0

    for seq in seqs:
        lf = LBL_DIR / f"{seq}.txt"
        if not lf.exists():
            continue
        gt_df = parse_labels(lf)
        paths = sorted((IMG_DIR / seq).glob("*.png"))
        if max_frames:
            paths = paths[:max_frames]
        retina = RetinaCore.golden_baseline()
        retina.threshold = TAU  # matches golden_baseline default (0.10)
        for i, p in enumerate(tqdm(paths, desc=f"{name} {seq}", leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            out = retina.process_frame(gray)          # advance memory every frame
            roi = retina.get_roi_bbox(out, frame_shape=img.shape)
            frame_gt = gt_df[gt_df["frame"] == i]
            if i < warmup or frame_gt.empty:
                continue

            gt_boxes = torch.tensor(
                frame_gt[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32)
            gt = [dict(boxes=gt_boxes, labels=torch.zeros(len(gt_boxes), dtype=torch.int64))]

            t0 = time.perf_counter()
            db, dc = predict_boxes(model, img, imgsz, conf, device)
            tot_dense_t += time.perf_counter() - t0

            crop, off = img, (0, 0)
            if roi is not None:
                crop = img[roi[1]:roi[3], roi[0]:roi[2]]
                off = (roi[0], roi[1])
                if crop.size == 0:
                    crop, off = img, (0, 0)
            active += int(roi is not None)
            t0 = time.perf_counter()
            sb, sc = predict_boxes(model, crop, imgsz, conf, device, offset=off)
            tot_sparse_t += time.perf_counter() - t0

            m_dense.update([dict(boxes=db, scores=dc,
                                 labels=torch.zeros(len(db), dtype=torch.int64))], gt)
            m_sparse.update([dict(boxes=sb, scores=sc,
                                  labels=torch.zeros(len(sb), dtype=torch.int64))], gt)
            n += 1

    d = float(m_dense.compute()["map_50"]) * 100
    s = float(m_sparse.compute()["map_50"]) * 100
    return {
        "model": name, "frames": n, "roi_returned_%": active / max(1, n) * 100,
        "dense_mAP50": d, "sparse_mAP50": s,
        "retention_%": s / d * 100 if d > 0 else 0.0,
        "speedup": tot_dense_t / tot_sparse_t if tot_sparse_t else 0.0,
    }


def main(args):
    np.random.seed(0)
    cv2.setRNGSeed(0)
    device = get_device()
    all_seqs = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    seqs = all_seqs[7:] if args.split == "test" else all_seqs
    print(f"[37] multi-model mAP retention | device={device} | imgsz={args.imgsz} "
          f"(matched dense/sparse) | {len(seqs)} seqs | models={args.models}")

    rows = [run_model(m, seqs, args.imgsz, args.conf, args.max_frames, args.warmup, device)
            for m in args.models]
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 90)
    print(f"DETECTOR-AGNOSTICISM (KITTI {args.split}, imgsz={args.imgsz} matched, "
          "class-agnostic mAP@0.5)")
    print("=" * 90)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    out = Path("results/02_Accuracy_Logs/table_multi_model_map.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolo11m"],
                    choices=["yolo11n", "yolo11m", "rtdetr-l"])
    ap.add_argument("--split", choices=["test", "all"], default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=8)
    main(ap.parse_args())
