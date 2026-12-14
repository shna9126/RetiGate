#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/34_framerate_resolution_robustness.py

WACV Round-2 (Rev. 1UWF: "hardcoded parameters coupled to resolution and frame
rate. An unscaled 35x35 dilation kernel could fragment motion regions at higher
resolutions like 4K, while temporal decay (lambda=0.10) implicitly assumes
10 FPS ... these fixed parameters risk breaking down across varying resolutions
or standard frame rates (30/60 FPS) without manual retuning").

Two robustness sweeps on KITTI Tracking:

  A) Frame-rate: temporal stride s in {1,2,3} simulates 10/5/3.3 FPS. For each
     we report GT-Containment Recall and ROI temporal-IoU stability under
     (i) fixed lambda=0.10 and (ii) FPS-scaled lambda (lambda' = 1-(1-0.10)^s),
     which keeps the ~1 s retention buffer constant. Shows whether one physical
     rule (constant-time memory) restores robustness.

  B) Resolution: upscale frames by factor r in {1,2} and extract the ROI with
     (i) fixed 35x35 dilation and (ii) resolution-scaled (35*r) dilation.
     Reports recall and mean ROI area, showing whether a resolution-scaled
     kernel prevents fragmentation.

Usage:
  python experiments/01_Tuning_and_Ablation/34_framerate_resolution_robustness.py
  python .../34_framerate_resolution_robustness.py --seqs 0006 0012 0015 0020 --max-frames 150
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
from retigate.utils.provenance import git_hash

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
    return (gt[0] >= roi[0]-m and gt[1] >= roi[1]-m
            and gt[2] <= roi[2]+m and gt[3] <= roi[3]+m)


def roi_from_mask(active_mask, frame_shape, dilation=35, pad=40, max_area_frac=0.10):
    """ROI extraction with configurable dilation kernel (mirrors get_roi_bbox).

    Returns (bbox_or_None, fallback_hit_bool) so the caller can track
    fallback-hit rate per (fps, resolution) condition alongside the
    speedup/area/recall numbers -- otherwise the resolution-scaling
    table hides the class of frames where the estimator gave up.
    """
    mask = active_mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilation, dilation))
    dil = cv2.dilate(mask, k, iterations=1)
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = frame_shape[:2]
    lim = max_area_frac * H * W
    rects = [cv2.boundingRect(c) for c in cnts if 200 < cv2.contourArea(c) <= lim]
    fallback = False
    if not rects:
        valid = sorted([(cv2.contourArea(c), cv2.boundingRect(c)) for c in cnts
                        if cv2.contourArea(c) > 200])
        if not valid:
            return None, False
        rects = [valid[0][1]]
        fallback = True
    x1 = min(b[0] for b in rects); y1 = min(b[1] for b in rects)
    x2 = max(b[0]+b[2] for b in rects); y2 = max(b[1]+b[3] for b in rects)
    return ((max(0, x1-pad), max(0, y1-pad), min(W, x2+pad), min(H, y2+pad)),
            fallback)


def temp_iou(a, b):
    if a is None or b is None:
        return 0.0
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0


def framerate_sweep(seqs, strides, max_frames, warmup):
    rows = []
    for s in strides:
        for scale_lambda in (False, True):
            lam = 1 - (1 - 0.10) ** s if scale_lambda else 0.10
            tp = gt = 0
            ious = []
            for seq in seqs:
                lf = LBL_DIR / f"{seq}.txt"
                if not lf.exists():
                    continue
                gt_df = parse_labels(lf)
                paths = sorted((IMG_DIR / seq).glob("*.png"))[::s]
                if max_frames:
                    paths = paths[:max_frames]
                retina = RetinaCore.golden_baseline()
                retina.threshold = 0.10  # paper Table 1 tau (matches golden_baseline default)
                retina.amacrine_decay = lam
                prev_roi = None
                for j, p in enumerate(tqdm(paths, desc=f"fps s={s} scaled={scale_lambda} {seq}", leave=False)):
                    orig_i = j * s
                    img = cv2.imread(str(p))
                    if img is None:
                        continue
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    rout = retina.process_frame(gray)
                    roi = retina.get_roi_bbox(rout, frame_shape=img.shape)
                    if j > 0:
                        ious.append(temp_iou(prev_roi, roi))
                    prev_roi = roi
                    if j < warmup:
                        continue
                    fg = gt_df[gt_df["frame"] == orig_i]
                    for _, g in fg.iterrows():
                        gt += 1
                        if contained([g.x1, g.y1, g.x2, g.y2], roi):
                            tp += 1
            rows.append({
                "Sweep": "frame-rate",
                "Stride (FPS)": f"{s} (~{10//s if s else 10} FPS)",
                "lambda rule": "FPS-scaled" if scale_lambda else "fixed 0.10",
                "lambda": round(lam, 3),
                "Recall (%)": tp / max(1, gt) * 100,
                "ROI Temp-IoU (%)": float(np.mean(ious) * 100) if ious else 0.0,
            })
    return rows


def resolution_sweep(seqs, scales, max_frames, warmup):
    rows = []
    for r in scales:
        for scaled_dil in (False, True):
            dil = 35 * r if scaled_dil else 35
            tp = gt = 0
            areas = []
            fallbacks = 0
            frames_with_roi = 0
            for seq in seqs:
                lf = LBL_DIR / f"{seq}.txt"
                if not lf.exists():
                    continue
                gt_df = parse_labels(lf)
                paths = sorted((IMG_DIR / seq).glob("*.png"))
                if max_frames:
                    paths = paths[:max_frames]
                retina = RetinaCore.golden_baseline()
                retina.threshold = 0.10  # paper Table 1 tau (matches golden_baseline default)
                for i, p in enumerate(tqdm(paths, desc=f"res r={r} scaled={scaled_dil} {seq}", leave=False)):
                    img = cv2.imread(str(p))
                    if img is None:
                        continue
                    if r > 1:
                        img = cv2.resize(img, None, fx=r, fy=r, interpolation=cv2.INTER_LINEAR)
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    rout = retina.process_frame(gray)
                    roi, fallback_hit = roi_from_mask(rout["active_mask"], img.shape, dilation=dil)
                    if i < warmup:
                        continue
                    if roi is not None:
                        frames_with_roi += 1
                        if fallback_hit:
                            fallbacks += 1
                    H, W = gray.shape
                    a = 100.0 if roi is None else (roi[2]-roi[0])*(roi[3]-roi[1])/(W*H)*100
                    areas.append(a)
                    fg = gt_df[gt_df["frame"] == i]
                    for _, g in fg.iterrows():
                        gt += 1
                        gtb = [g.x1*r, g.y1*r, g.x2*r, g.y2*r]
                        if contained(gtb, roi):
                            tp += 1
            rows.append({
                "Sweep": "resolution",
                "Scale": f"{r}x",
                "Dilation rule": f"scaled {dil}x{dil}" if scaled_dil else "fixed 35x35",
                "Recall (%)": tp / max(1, gt) * 100,
                "Mean ROI area (%)": float(np.mean(areas)) if areas else 100.0,
                "Area p95 (%)": float(np.percentile(areas, 95)) if areas else 100.0,
                "Fallback hit rate (%)": (fallbacks / frames_with_roi * 100) if frames_with_roi else 0.0,
            })
    return rows


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)
    seqs = args.seqs
    fr = framerate_sweep(seqs, args.strides, args.max_frames, args.warmup)
    rr = resolution_sweep(seqs, args.scales, args.max_frames, args.warmup)
    pd.set_option("display.width", 200)
    df_fr, df_rr = pd.DataFrame(fr), pd.DataFrame(rr)
    print("\n" + "=" * 80)
    print("A) FRAME-RATE ROBUSTNESS (fixed vs FPS-scaled lambda)")
    print("=" * 80)
    print(df_fr.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n" + "=" * 80)
    print("B) RESOLUTION ROBUSTNESS (fixed vs resolution-scaled dilation)")
    print("=" * 80)
    print(df_rr.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    Path("results/04_Ablations").mkdir(parents=True, exist_ok=True)
    stamp = RetinaCore.golden_baseline().stamp()
    prov = {**stamp, "git": git_hash(Path(".")), "seqs": ",".join(seqs)}
    for out, df in (
        (Path("results/04_Ablations/table_framerate_robustness.csv"), df_fr),
        (Path("results/04_Ablations/table_resolution_robustness.csv"), df_rr),
    ):
        with open(out, "w") as f:
            f.write("# " + ", ".join(f"{k}={v}" for k, v in prov.items()) + "\n")
        df.to_csv(out, index=False, mode="a")
    print("\nSaved -> results/04_Ablations/table_framerate_robustness.csv, "
          "table_resolution_robustness.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=["0006", "0012", "0015", "0020"])
    ap.add_argument("--strides", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--scales", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--max-frames", type=int, default=150)
    ap.add_argument("--warmup", type=int, default=8)
    main(ap.parse_args())
