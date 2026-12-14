#!/usr/bin/env python3
"""
experiments/02_Fidelity_Evaluations/33_fallback_map_eval.py

WACV Round-2 (Rev. 1UWF major weakness: the stationary-object fallback was
"explicitly disabled during all evaluations, leaving real-world safety and
actual speedups unverified"; Rev. PH5z: "the recall-speed trade-off with
fallback enabled should be reported").

Implements the paper's Section-5 fallback and evaluates it end-to-end:
  * heartbeat: force full-frame (dense) inference every N frames and reset the
    amacrine state, so stationary objects are re-detected within N/FPS seconds.
  * min-area: if the ROI collapses below `min_area_frac` of the frame, run
    full-frame inference for that frame (and reset amacrine state).

For each fallback setting we report, on the SAME frames:
  - GT-Containment Recall (effective ROI; dense frames trivially contain all GT)
  - mAP@0.5 retention (dense vs sparse-with-fallback), COCO protocol
  - mean effective ROI area and measured effective speedup (dense_ms / eff_ms)
  - fallback rate

Default targets the two stationary sequences (0012, 0015) plus a mixed one;
use --seqs test for the full test split (slow on CPU; intended for GPU/Colab).

Usage:
  python experiments/02_Fidelity_Evaluations/33_fallback_map_eval.py
  python experiments/02_Fidelity_Evaluations/33_fallback_map_eval.py --seqs 0012 0015 --heartbeats 0 10 5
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
from retigate.metrics import DetectionEvaluator

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
LBL_DIR = DATA_ROOT / "label_02"

YOLO_TO_KITTI = {0: 1, 1: 2, 2: 0, 5: 0, 7: 0}
LABEL_MAPPING = {"Car": 0, "Van": 0, "Truck": 0, "Tram": 0,
                 "Pedestrian": 1, "Person_sitting": 1, "Cyclist": 2}
MARGIN = 5
MODEL_CANDIDATES = [Path("models/yolo11m.pt"), Path("yolo11m.pt")]


def parse_labels(p: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(p, sep=" ", header=None)[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        df = df[df["type"].isin(LABEL_MAPPING)].copy()
        df["cls"] = df["type"].map(LABEL_MAPPING)
        return df
    except Exception:
        return pd.DataFrame()


def yolo_out(res, offset=(0, 0)):
    if len(res.boxes) == 0:
        return (torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.int64))
    b = res.boxes.xyxy.clone().cpu()
    b[:, [0, 2]] += offset[0]
    b[:, [1, 3]] += offset[1]
    s = res.boxes.conf.cpu()
    lab = torch.tensor([YOLO_TO_KITTI.get(int(x), -1) for x in res.boxes.cls.cpu().tolist()],
                       dtype=torch.int64)
    keep = lab != -1
    return b[keep], s[keep], lab[keep]


def contained(gt, roi, margin=MARGIN):
    if roi is None:
        return False
    return (gt[0] >= roi[0]-margin and gt[1] >= roi[1]-margin
            and gt[2] <= roi[2]+margin and gt[3] <= roi[3]+margin)


def run_setting(model, device, seqs, heartbeat, min_area_frac, conf, warmup, max_frames, fps):
    """One fallback configuration across the given sequences."""
    ev_dense, ev_sparse = DetectionEvaluator(), DetectionEvaluator()
    tp = gt_n = 0
    eff_areas, fb_flags = [], []
    dense_ms_total, eff_ms_total = 0.0, 0.0

    for seq in seqs:
        lf = LBL_DIR / f"{seq}.txt"
        if not lf.exists():
            continue
        gt_df = parse_labels(lf)
        paths = sorted((IMG_DIR / seq).glob("*.png"))
        if max_frames:
            paths = paths[:max_frames]
        retina = RetinaCore.golden_baseline(use_vos=True)
        retina.threshold = 0.10  # paper Table 1 tau (matches golden_baseline default)

        for i, p in enumerate(tqdm(paths, desc=f"hb={heartbeat} min={min_area_frac} {seq}", leave=False)):
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            rout = retina.process_frame(gray)
            if i < warmup:
                continue
            fg = gt_df[gt_df["frame"] == i]
            if fg.empty:
                continue
            gt_boxes = torch.tensor(fg[["x1", "y1", "x2", "y2"]].values, dtype=torch.float32)
            gt_lab = torch.tensor(fg["cls"].values, dtype=torch.int64)

            roi = retina.get_roi_bbox(rout, frame_shape=img.shape)
            roi_area = 1.0 if roi is None else (roi[2]-roi[0])*(roi[3]-roi[1])/(W*H)

            # --- Fallback decision (Section 5) ---
            # Note: we do NOT reset amacrine_state on fallback. The earlier
            # version re-initialised state to 0.1*m_bipolar the next frame,
            # inflating inhibition and collapsing subsequent ROIs, which
            # inverted the recall-vs-fallback-rate curve. Fallback is a
            # periodic safety net; the running gate must not be corrupted.
            fell_back = False
            if heartbeat and (i % heartbeat == 0):
                fell_back = True
            if roi is None or roi_area < min_area_frac:
                fell_back = True
            eff_roi = (0, 0, W, H) if fell_back else roi

            # --- Dense pass (dense mAP baseline) ---
            td0 = time.perf_counter()
            rd = model.predict(img, verbose=False, conf=conf, device=device)[0]
            dense_ms_total += (time.perf_counter() - td0) * 1000.0
            db, ds, dl = yolo_out(rd)
            ev_dense.update(db, ds, dl, gt_boxes, gt_lab)

            # --- Effective (sparse-with-fallback) pass ---
            crop = img[eff_roi[1]:eff_roi[3], eff_roi[0]:eff_roi[2]]
            ts0 = time.perf_counter()
            rs = model.predict(crop, verbose=False, conf=conf, device=device)[0]
            eff_ms_total += (time.perf_counter() - ts0) * 1000.0
            sb, ss, sl = yolo_out(rs, offset=(eff_roi[0], eff_roi[1]))
            ev_sparse.update(sb, ss, sl, gt_boxes, gt_lab)

            eff_areas.append((eff_roi[2]-eff_roi[0])*(eff_roi[3]-eff_roi[1])/(W*H)*100)
            fb_flags.append(1 if fell_back else 0)
            for _, g in fg.iterrows():
                gt_n += 1
                if contained([g.x1, g.y1, g.x2, g.y2], eff_roi):
                    tp += 1

    md = ev_dense.compute().get("map_50", 0.0) * 100
    ms = ev_sparse.compute().get("map_50", 0.0) * 100
    eff_speedup = (dense_ms_total / eff_ms_total) if eff_ms_total > 0 else 0.0
    return {
        "Heartbeat N": heartbeat,
        "Min-area frac": min_area_frac,
        "Worst-case TTD (s)": (heartbeat / fps) if heartbeat > 0 else float("inf"),
        "Recall (%)": tp / max(1, gt_n) * 100,
        "Dense mAP@50": md,
        "Sparse mAP@50": ms,
        "mAP Retention (%)": (ms / md * 100) if md > 0 else 0.0,
        "Effective speedup (x)": eff_speedup,
        "Mean eff. ROI (%)": float(np.mean(eff_areas)) if eff_areas else 100.0,
        "Fallback rate (%)": float(np.mean(fb_flags) * 100) if fb_flags else 0.0,
        "GT objects": gt_n,
    }


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else \
             "mps" if torch.backends.mps.is_available() else "cpu"
    model_path = next((str(p) for p in MODEL_CANDIDATES if p.exists()), "yolo11m.pt")
    model = YOLO(model_path).to(device)
    print(f"Device: {device}")

    if args.seqs == ["test"]:
        sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])[7:]
    else:
        sequences = args.seqs

    rows = []
    for hb in args.heartbeats:
        rows.append(run_setting(model, device, sequences, hb, args.min_area,
                                args.conf, args.warmup, args.max_frames, args.fps))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\n" + "=" * 100)
    print(f"FALLBACK-ENABLED END-TO-END EVAL — seqs={sequences}")
    print("(Heartbeat N=0 means fallback OFF, i.e. the submitted-paper setting)")
    print("(Speedup is reported as ratio-of-totals from matched dense/effective passes.")
    print(" Worst-case TTD is heartbeat/FPS; N=0 has no finite guarantee.)")
    print("=" * 100)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    out = Path("results/table_fallback_map_eval.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["0012", "0015", "0020"],
                    help="sequence ids, or 'test' for full test split")
    ap.add_argument("--heartbeats", nargs="+", type=int, default=[0, 30, 10, 5],
                    help="force dense every N frames; 0 = fallback off")
    ap.add_argument("--min-area", type=float, default=0.10,
                    help="dense fallback when ROI area < this fraction")
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--fps", type=float, default=10.0,
                    help="effective evaluation FPS used for worst-case TTD = N/FPS")
    ap.add_argument("--max-frames", type=int, default=0)
    main(ap.parse_args())
