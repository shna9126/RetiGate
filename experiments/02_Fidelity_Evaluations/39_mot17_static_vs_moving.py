#!/usr/bin/env python3
"""
experiments/02_Fidelity_Evaluations/39_mot17_static_vs_moving.py

WACV Round-2 (§4.3, the operating-envelope thesis as a controlled natural experiment):
RetiGate is a MOTION gate, so its benefit should depend on relative ego-motion.
MOT17 train gives the cleanest possible test: the SAME task/protocol with the ONLY
variable being camera motion.

  STATIC camera  : MOT17-02, MOT17-04, MOT17-09   (fixed surveillance)
  MOVING camera  : MOT17-05, MOT17-10, MOT17-11, MOT17-13 (handheld / moving platform)

Prediction (the envelope): static cameras -> high pixel sparsity, small ROI, high
containment recall (big savings); moving cameras -> ego-motion excites the whole
frame -> sparsity collapses, ROI approaches full frame (near-parity). If this holds,
the paper's central claim becomes an empirically characterised operating envelope
rather than an unqualified speedup.

Controls:
  * Temporal regime held constant: MOT17 is 30 FPS, KITTI ~10 FPS. We subsample by
    --fps-stride (default 3 -> ~10 FPS) so lambda=0.10's ~1 s memory is comparable
    across datasets and camera motion is the only variable. RetiGate memory advances
    on every KEPT frame.
  * GT = evaluated pedestrians only (flag==1, class==1), boxes L,T,W,H -> x1,y1,x2,y2.

Metrics per sequence + per group: mean pixel sparsity (%), single-box GT-containment
recall (%), mean ROI area (%).

Usage:
  python experiments/02_Fidelity_Evaluations/39_mot17_static_vs_moving.py
  python .../39_mot17_static_vs_moving.py --max-frames 200 --fps-stride 3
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

TRAIN = Path("data/mot17/MOT17/train")
CAMERA = {
    "MOT17-02-DPM": "static", "MOT17-04-DPM": "static", "MOT17-09-DPM": "static",
    "MOT17-05-DPM": "moving", "MOT17-10-DPM": "moving",
    "MOT17-11-DPM": "moving", "MOT17-13-DPM": "moving",
}
MARGIN = 5
TAU = 0.10


def parse_gt(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, header=None)
    df = df.iloc[:, :9]
    df.columns = ["frame", "id", "x", "y", "w", "h", "flag", "cls", "vis"]
    df = df[(df["flag"] == 1) & (df["cls"] == 1)].copy()
    df["x1"] = df["x"]; df["y1"] = df["y"]
    df["x2"] = df["x"] + df["w"]; df["y2"] = df["y"] + df["h"]
    return df[["frame", "x1", "y1", "x2", "y2"]]


def contained(gt, roi, m=MARGIN):
    if roi is None:
        return False
    return (gt[0] >= roi[0]-m and gt[1] >= roi[1]-m
            and gt[2] <= roi[2]+m and gt[3] <= roi[3]+m)


def area_pct(roi, W, H):
    if roi is None:
        return 100.0
    return (roi[2]-roi[0]) * (roi[3]-roi[1]) / (W * H) * 100.0


def run_seq(seq_dir: Path, max_frames, fps_stride, warmup):
    gt_df = parse_gt(seq_dir / "gt" / "gt.txt")
    paths = sorted((seq_dir / "img1").glob("*.jpg"))[::fps_stride]
    if max_frames:
        paths = paths[:max_frames]
    retina = RetinaCore.golden_baseline()
    retina.threshold = TAU  # matches golden_baseline default (0.10)
    spars, areas, tp, gt_n = [], [], 0, 0
    for k, p in enumerate(tqdm(paths, desc=seq_dir.name, leave=False)):
        img = cv2.imread(str(p))
        if img is None:
            continue
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out = retina.process_frame(gray)
        roi = retina.get_roi_bbox(out, frame_shape=img.shape)
        if k < warmup:
            continue
        orig_frame = k * fps_stride + 1  # MOT17 frames are 1-indexed
        frame_gt = gt_df[gt_df["frame"] == orig_frame]
        spars.append(float(out["sparsity"]) * 100)
        areas.append(area_pct(roi, W, H))
        for _, g in frame_gt.iterrows():
            gt_n += 1
            if contained([g.x1, g.y1, g.x2, g.y2], roi):
                tp += 1
    return {
        "sequence": seq_dir.name, "camera": CAMERA[seq_dir.name],
        "frames": len(spars),
        "sparsity_%": float(np.mean(spars)) if spars else 0.0,
        "containment_recall_%": tp / gt_n * 100 if gt_n else 0.0,
        "mean_roi_area_%": float(np.mean(areas)) if areas else 100.0,
        "gt_objects": gt_n,
    }


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)
    seqs = sorted([d for d in TRAIN.iterdir() if d.is_dir() and d.name in CAMERA])
    print(f"[39] MOT17 static-vs-moving | {len(seqs)} seqs | fps-stride={args.fps_stride} "
          f"(30->~{30//args.fps_stride} FPS) | tau={TAU}")
    rows = [run_seq(d, args.max_frames, args.fps_stride, args.warmup) for d in seqs]
    df = pd.DataFrame(rows)

    # group aggregate (weighted by gt for recall, by frames for sparsity/area)
    grp = []
    for cam in ["static", "moving"]:
        g = df[df.camera == cam]
        gt_tot = g["gt_objects"].sum()
        rec = (g["containment_recall_%"] * g["gt_objects"]).sum() / gt_tot if gt_tot else 0.0
        fr = g["frames"].sum()
        grp.append({
            "sequence": f"** {cam.upper()} **", "camera": cam, "frames": fr,
            "sparsity_%": (g["sparsity_%"] * g["frames"]).sum() / fr if fr else 0.0,
            "containment_recall_%": rec,
            "mean_roi_area_%": (g["mean_roi_area_%"] * g["frames"]).sum() / fr if fr else 0.0,
            "gt_objects": gt_tot,
        })
    out_df = pd.concat([df, pd.DataFrame(grp)], ignore_index=True)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 90)
    print("MOT17 OPERATING ENVELOPE: STATIC vs MOVING CAMERA (RetiGate, tau=0.10)")
    print("=" * 90)
    print(out_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    s = out_df[out_df.sequence == "** STATIC **"].iloc[0]
    m = out_df[out_df.sequence == "** MOVING **"].iloc[0]
    print(f"\n[ENVELOPE] static vs moving: sparsity {s['sparsity_%']:.1f}% vs "
          f"{m['sparsity_%']:.1f}% | ROI area {s['mean_roi_area_%']:.1f}% vs "
          f"{m['mean_roi_area_%']:.1f}% | recall {s['containment_recall_%']:.1f}% vs "
          f"{m['containment_recall_%']:.1f}%")

    out = Path("results/02_Accuracy_Logs/table_mot17_static_vs_moving.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--fps-stride", type=int, default=3, help="30 FPS -> ~10 FPS at 3")
    ap.add_argument("--warmup", type=int, default=8)
    main(ap.parse_args())
