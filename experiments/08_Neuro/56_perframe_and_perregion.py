#!/usr/bin/env python3
"""
experiments/08_Neuro/56_perframe_and_perregion.py

Item from the follow-up review: retinal locality applied to representation
selection.

Per frame we compute:
  * retina active_mask (shipped path)
  * ORB matches prev->curr, RANSAC homography, per-match (x, y, residual)
    -> median residual per frame + a 16x16 block residual field
    -> block field back-fills empty blocks by nearest-neighbour, then
       Gaussian-smooths the field
  * dilated_mask = dilate(active, k_dilate)
  * closed_mask  = morph_close(active, k_close)
  * per-region mask: for each pixel, take dilated OR closed based on the
    residual at the pixel's block (>= tau -> closed, else -> dilated)
  * ROI (union+pad+max_area_frac cap) for each of {dilated, closed,
    per_region}, plus per-GT-object IoG containment counts

Downstream (script 57) uses this to compute:
  * per-sequence switch (median residual over sequence, current published)
  * per-frame switch    (this frame's median residual)
  * per-region switch   (already computed here)

Output: results/07_Neuro/table_perframe_perregion_<val|test>.csv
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
sys.path.append(str(Path(__file__).resolve().parents[2] / "experiments" / "01_Tuning_and_Ablation"))
from retigate import RetinaCore
from _pilot_common import (  # type: ignore
    iog_covered, roi_union_from_mask, load_kitti_gt, KITTI_IMG_DIR,
    IOG_THRESHOLD,
)

TAU = 0.10
K_DILATE = 35
K_CLOSE = 45
PAD = 40
MAX_AREA_FRAC = 0.10
POST_MIN_COMPONENT_PX = 200

BLOCK_PX = 32
SMOOTH_SIGMA_BLOCKS = 1.5


def compute_residuals(orb, matcher, prev_kps, prev_des, gray):
    """Return (median_residual, list of (x, y, residual)) for this frame."""
    kps, des = orb.detectAndCompute(gray, None)
    residuals = []
    if (prev_des is not None and des is not None
            and len(prev_des) >= 4 and len(des) >= 4):
        matches = matcher.match(prev_des, des)
        if len(matches) > 10:
            src = np.float32(
                [prev_kps[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst = np.float32(
                [kps[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if H is not None and mask is not None:
                mask = mask.ravel().astype(bool)
                if mask.sum() >= 4:
                    src_h = np.hstack(
                        [src.reshape(-1, 2)[mask],
                         np.ones((mask.sum(), 1), np.float32)])
                    proj = (H @ src_h.T).T
                    proj = proj[:, :2] / np.maximum(1e-9, proj[:, 2:3])
                    dst_pts = dst.reshape(-1, 2)[mask]
                    residuals_arr = np.linalg.norm(proj - dst_pts, axis=1)
                    xy = dst_pts
                    residuals = list(zip(xy[:, 0], xy[:, 1], residuals_arr))
    med = float(np.median([r for _, _, r in residuals])) if residuals else float("nan")
    return med, residuals, kps, des


def residual_field(residuals, H, W, block_px=BLOCK_PX):
    """Return (nH, nW) residual field, back-filled and smoothed."""
    nH = int(np.ceil(H / block_px))
    nW = int(np.ceil(W / block_px))
    grid_sum = np.zeros((nH, nW), np.float32)
    grid_cnt = np.zeros((nH, nW), np.float32)
    for x, y, r in residuals:
        bi = min(nH - 1, max(0, int(y // block_px)))
        bj = min(nW - 1, max(0, int(x // block_px)))
        grid_sum[bi, bj] += r
        grid_cnt[bi, bj] += 1.0
    field = np.where(grid_cnt > 0, grid_sum / np.maximum(grid_cnt, 1e-9),
                     np.nan)

    # Nearest-neighbour fill for empty cells.
    if np.any(np.isnan(field)):
        ys, xs = np.where(~np.isnan(field))
        vals = field[ys, xs]
        if len(vals) == 0:
            field[:] = 0.0
        else:
            ys2, xs2 = np.where(np.isnan(field))
            for i, (yi, xi) in enumerate(zip(ys2, xs2)):
                d2 = (ys - yi) ** 2 + (xs - xi) ** 2
                field[yi, xi] = float(vals[int(np.argmin(d2))])

    # Small Gaussian smoothing in block units.
    field = cv2.GaussianBlur(field, (0, 0), sigmaX=SMOOTH_SIGMA_BLOCKS,
                             sigmaY=SMOOTH_SIGMA_BLOCKS,
                             borderType=cv2.BORDER_REFLECT)
    return field, nH, nW


def per_region_mask(active, dilated, closed, field, tau, block_px=BLOCK_PX):
    """Choose dilated or closed pixel-wise based on the residual field."""
    H, W = active.shape
    # Upsample the field to full pixel resolution.
    field_full = cv2.resize(
        field, (W, H), interpolation=cv2.INTER_LINEAR)
    use_close = field_full >= tau
    return np.where(use_close, closed, dilated).astype(np.uint8)


def evaluate_roi(mask_u8, frame_shape, gt_boxes):
    roi = roi_union_from_mask(mask_u8, frame_shape, PAD,
                              MAX_AREA_FRAC, POST_MIN_COMPONENT_PX)
    if roi is None:
        area = 0.0
        tp = 0
        gt = len(gt_boxes)
    else:
        H, W = frame_shape[:2]
        area = ((roi[2] - roi[0]) * (roi[3] - roi[1])
                / float(W * H) * 100.0)
        tp = sum(1 for gb in gt_boxes if iog_covered(gb, roi))
        gt = len(gt_boxes)
    return {"tp": int(tp), "gt": int(gt), "area_%": float(area)}


def run(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)

    seqs = args.sequences.split(",")
    rows = []

    for seq in seqs:
        paths = sorted((KITTI_IMG_DIR / seq).glob("*.png"))
        if args.max_frames_per_seq > 0:
            paths = paths[:args.max_frames_per_seq]
        gt_by_frame = load_kitti_gt(seq)

        rc = RetinaCore.golden_baseline()
        rc.threshold = TAU
        orb = cv2.ORB_create(nfeatures=1000, fastThreshold=10)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        prev_kps, prev_des = None, None

        # Per-sequence tau for the per-region baseline. We hard-code the
        # published tau=0.30; the sweep on the tau_switch happens in the
        # downstream analyzer.
        tau_perreg = args.tau

        for p in tqdm(paths, desc=seq, leave=False):
            img = cv2.imread(str(p))
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            med_res, residuals, kps, des = compute_residuals(
                orb, matcher, prev_kps, prev_des, gray)
            prev_kps, prev_des = kps, des

            out = rc.process_frame(gray)
            active = (out["active_mask"].astype(np.uint8)) * 255

            kd = cv2.getStructuringElement(cv2.MORPH_RECT, (K_DILATE, K_DILATE))
            kc = cv2.getStructuringElement(cv2.MORPH_RECT, (K_CLOSE, K_CLOSE))
            dilated = cv2.dilate(active, kd, iterations=1)
            closed = cv2.morphologyEx(active, cv2.MORPH_CLOSE, kc)

            frame_idx = int(p.stem)
            gt_boxes = gt_by_frame.get(frame_idx, [])

            H, W = gray.shape
            perreg_variants = [0.10, 0.20, 0.30, 0.50, 0.70]
            perreg_results = {}
            if residuals:
                field, nH, nW = residual_field(residuals, H, W)
                field_full = cv2.resize(
                    field, (W, H), interpolation=cv2.INTER_LINEAR)
                for tv in perreg_variants:
                    use_close = field_full >= tv
                    perreg = np.where(use_close, closed, dilated).astype(np.uint8)
                    r_pv = evaluate_roi(perreg, img.shape, gt_boxes)
                    perreg_results[tv] = r_pv
                    if tv == tau_perreg:
                        r_pre = r_pv
                mean_field = float(np.mean(field))
                frac_close = float((field_full >= tau_perreg).mean())
            else:
                for tv in perreg_variants:
                    perreg_results[tv] = evaluate_roi(dilated, img.shape,
                                                     gt_boxes)
                r_pre = perreg_results[tau_perreg]
                mean_field = float("nan")
                frac_close = float("nan")

            r_dil = evaluate_roi(dilated, img.shape, gt_boxes)
            r_clo = evaluate_roi(closed, img.shape, gt_boxes)

            row = {
                "sequence": seq,
                "frame": frame_idx,
                "median_residual_px": med_res,
                "mean_field_px": mean_field,
                "frac_close_pixels": frac_close,
                "gt_count": r_dil["gt"],
                "tp_dilate": r_dil["tp"], "area_dilate_%": r_dil["area_%"],
                "tp_close":  r_clo["tp"], "area_close_%":  r_clo["area_%"],
                "tp_perreg": r_pre["tp"], "area_perreg_%": r_pre["area_%"],
                "n_residuals": len(residuals),
            }
            for tv, r_pv in perreg_results.items():
                row[f"tp_perreg_t{tv:g}"] = r_pv["tp"]
                row[f"area_perreg_t{tv:g}_%"] = r_pv["area_%"]
            rows.append(row)

    df = pd.DataFrame(rows)
    out_dir = Path("results/07_Neuro")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"table_perframe_perregion_{args.tag}.csv"
    df.to_csv(out_p, index=False)
    print(f"[56] Saved -> {out_p}")

    # Quick aggregate diagnostic.
    for op in ["dilate", "close", "perreg"]:
        tp = df[f"tp_{op}"].sum()
        gt = df["gt_count"].sum()
        area = float((df[f"area_{op}_%"] * 1.0).mean())
        print(f"  {op:8s} : cont_micro={tp/gt*100 if gt else float('nan'):.2f}%  "
              f"mean_area={area:.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequences", type=str, required=True)
    ap.add_argument("--max-frames-per-seq", type=int, default=100)
    ap.add_argument("--tag", type=str, required=True,
                    help="Suffix for output CSV (e.g. val7, test14).")
    ap.add_argument("--tau", type=float, default=0.30,
                    help="tau_switch for the per-region composition rule.")
    run(ap.parse_args())
