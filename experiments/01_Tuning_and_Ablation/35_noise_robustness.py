#!/usr/bin/env python3
"""experiments/01_Tuning_and_Ablation/35_noise_robustness.py

WACV Round-2, Rev. 1UWF (major weakness): dynamic noise (heavy rain,
shadows) risks false motion signals that could trigger widespread false
alarms and collapse sparsity - a failure mode left unaddressed.

This experiment injects synthetic pixel noise (isotropic Gaussian),
rain streaks (directional), and shadow flicker (low-freq multiplicative)
at increasing strength on KITTI tracking sequences, and measures whether
RetiGate's M-gating (the shipped 4-stage pipeline, v2.0) preserves
sparsity, containment recall, and ROI compactness under each stressor.

The former M-vs-SAC comparison at each noise level was retired with the
SAC stage in v2.0; the SAC-gating ablation now lives in Table 8 via
``retigate.variants.sac_gate.SACGateVariant``.

Usage:
  python experiments/01_Tuning_and_Ablation/35_noise_robustness.py
  python .../35_noise_robustness.py --seqs 0006 0012 0015 0020 --max-frames 150
  python .../35_noise_robustness.py --split test        # all test seqs 0007-0020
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
LBL_DIR = DATA_ROOT / "label_02"
GT_CLASSES = ["Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist"]
MARGIN = 5
TAU = 0.10


# --------------------------- labels / geometry ---------------------------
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
    """Single-box ROI from a boolean mask (mirrors get_roi_bbox logic)."""
    mask = active_mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilation, dilation))
    dil = cv2.dilate(mask, k, iterations=1)
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = frame_shape[:2]
    lim = max_area_frac * H * W
    rects = [cv2.boundingRect(c) for c in cnts if 200 < cv2.contourArea(c) <= lim]
    if not rects:
        valid = sorted([(cv2.contourArea(c), cv2.boundingRect(c)) for c in cnts
                        if cv2.contourArea(c) > 200])
        if not valid:
            return None
        rects = [valid[0][1]]
    x1 = min(b[0] for b in rects); y1 = min(b[1] for b in rects)
    x2 = max(b[0]+b[2] for b in rects); y2 = max(b[1]+b[3] for b in rects)
    return (max(0, x1-pad), max(0, y1-pad), min(W, x2+pad), min(H, y2+pad))


def area_pct(roi, W, H):
    if roi is None:
        return 100.0
    return (roi[2]-roi[0]) * (roi[3]-roi[1]) / (W * H) * 100.0


# --------------------------- noise models ---------------------------
def add_gaussian(gray, sigma, rng):
    """Isotropic pixel noise (no preferred direction) - SAC's hypothesized target."""
    if sigma <= 0:
        return gray
    noisy = gray.astype(np.float32) + rng.normal(0.0, sigma, gray.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_rain(gray, density, rng):
    """Near-vertical bright streaks (directional, dynamic)."""
    if density <= 0:
        return gray
    out = gray.copy()
    H, W = gray.shape
    n = int(density * H * W / 100.0)
    xs = rng.integers(0, W, n)
    ys = rng.integers(0, H, n)
    length = rng.integers(6, 18, n)
    slant = rng.integers(-2, 3, n)
    for x, y, L, s in zip(xs, ys, length, slant):
        cv2.line(out, (int(x), int(y)),
                 (int(x + s), int(min(H - 1, y + L))), 255, 1)
    return out


def add_shadow(gray, strength, rng):
    """Low-frequency multiplicative darkening that flickers frame-to-frame."""
    if strength <= 0:
        return gray
    H, W = gray.shape
    field = rng.uniform(1.0 - strength, 1.0, (4, 4)).astype(np.float32)
    field = cv2.resize(field, (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(gray.astype(np.float32) * field, 0, 255).astype(np.uint8)


NOISE = {
    "clean":    (lambda g, lvl, rng: g,            [0]),
    "gaussian": (add_gaussian,                     [10, 25, 40]),
    "rain":     (add_rain,                         [0.5, 1.0, 2.0]),
    "shadow":   (add_shadow,                       [0.3, 0.5, 0.7]),
}


# --------------------------- sweep ---------------------------
def run(seqs, max_frames, warmup):
    rows = []
    for ntype, (fn, levels) in NOISE.items():
        for lvl in levels:
            acc = dict(spars=[], areas=[], tp=0, gt=0,
                       fallback_hits=0, frames_with_roi=0)
            for seq in seqs:
                lf = LBL_DIR / f"{seq}.txt"
                if not lf.exists():
                    continue
                gt_df = parse_labels(lf)
                paths = sorted((IMG_DIR / seq).glob("*.png"))
                if max_frames:
                    paths = paths[:max_frames]
                # Deterministic per (noise, level, seq); RetiGate temporal state
                # advances every frame so its memory is unaffected by subsampling.
                rng = np.random.default_rng(abs(hash((ntype, lvl, seq))) % (2**32))
                retina = RetinaCore.golden_baseline()
                retina.threshold = TAU  # matches golden_baseline default (0.10)
                for i, p in enumerate(tqdm(paths, desc=f"{ntype}={lvl} {seq}", leave=False)):
                    img = cv2.imread(str(p))
                    if img is None:
                        continue
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    gray = fn(gray, lvl, rng)
                    out = retina.process_frame(gray)
                    if i < warmup:
                        continue
                    m_mask = out["active_mask"]
                    frame_gt = gt_df[gt_df["frame"] == i]
                    spars = 1.0 - m_mask.sum() / m_mask.size
                    roi, diag = retina.get_roi_bbox_with_diag(
                        out, frame_shape=img.shape,
                    )
                    if roi is not None:
                        acc["frames_with_roi"] += 1
                        if diag.get("fallback_hit"):
                            acc["fallback_hits"] += 1
                    acc["spars"].append(spars * 100)
                    acc["areas"].append(area_pct(roi, img.shape[1], img.shape[0]))
                    for _, g in frame_gt.iterrows():
                        acc["gt"] += 1
                        if contained([g.x1, g.y1, g.x2, g.y2], roi):
                            acc["tp"] += 1

            gt = max(1, acc["gt"])
            n_bbox = max(1, acc["frames_with_roi"])
            rows.append({
                "noise": ntype, "level": lvl,
                "sparsity_%": float(np.mean(acc["spars"])) if acc["spars"] else 0.0,
                "containment_recall_%": acc["tp"] / gt * 100,
                "mean_roi_area_%": float(np.mean(acc["areas"])) if acc["areas"] else 100.0,
                "area_p95_%": float(np.percentile(acc["areas"], 95)) if acc["areas"] else 100.0,
                "fallback_hit_rate_%": acc["fallback_hits"] / n_bbox * 100,
                "gt_objects": acc["gt"],
            })
    return pd.DataFrame(rows)


def main(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)
    all_seqs = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    if args.seqs:
        seqs = args.seqs
    elif args.split == "test":
        seqs = all_seqs[7:]
    else:
        seqs = all_seqs
    print(f"[35] noise robustness sweep on {len(seqs)} seq(s): {seqs}")
    df = run(seqs, args.max_frames, args.warmup)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 90)
    print("NOISE ROBUSTNESS (KITTI, M-gating, tau=0.10)")
    print("=" * 90)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    out = Path("results/04_Ablations/table_noise_robustness.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="+", default=None,
                    help="explicit sequence ids (default: test split 0007-0020)")
    ap.add_argument("--split", choices=["test", "all"], default="test")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=8)
    main(ap.parse_args())
