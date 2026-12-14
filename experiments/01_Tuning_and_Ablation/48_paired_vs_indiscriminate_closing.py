#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/48_paired_vs_indiscriminate_closing.py

Item 3 of the review follow-up: does ON/OFF polarity pairing do
discriminative work when combined with closing?

Setup on 0019 only (the sequence where closing is a Pareto win over
shipped dilation):

  A. shipped_bipolar_dilate35    -- reference
  B. shipped_bipolar_close@k     -- indiscriminate closing (E1 winner)
  C. paired_restricted_close@k   -- closing but only within the paired
                                    region PAIR_D = dilate(on,D) & dilate(off,D)
     i.e. result = mask | (close(mask,k) & paired_region)

If C Pareto-dominates B at matched area, ON/OFF is doing real work
(discriminative extent recovery). If C never beats B, ON/OFF is dead.

Same tau=0.10, pad=40, max_area_frac=0.10, post_min_component=200
throughout, so the only variable is the pre-ROI mask.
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
sys.path.append(str(Path(__file__).resolve().parent))
from retigate import RetinaCore
from _pilot_common import (  # type: ignore
    area_pct, iog_covered, iter_pilot, roi_union_from_mask,
)


def polarity_masks(rc: RetinaCore, gray: np.ndarray, tau: float,
                   state_on_ref: dict, state_off_ref: dict):
    """Signed-DoG split. Uses independent per-polarity IIR + inhibition
    on top of the shipped retina front-end (kernels + decay + omega).
    state_on_ref/off_ref are single-element dicts so the caller can carry
    them across frames without a class.
    """
    img = gray.astype(np.float32) / 255.0
    m_c = cv2.sepFilter2D(img, -1, rc.m_center_k1d, rc.m_center_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(img, -1, rc.m_surround_k1d, rc.m_surround_k1d,
                          borderType=cv2.BORDER_REFLECT)
    dog = m_c - m_s
    on = np.maximum(0.0, dog)
    off = np.maximum(0.0, -dog)

    if state_on_ref["s"] is None or state_on_ref["s"].shape != on.shape:
        state_on_ref["s"] = np.zeros_like(on)
        state_off_ref["s"] = np.zeros_like(off)
    state_on_ref["s"] = (rc.amacrine_decay * on
                         + (1 - rc.amacrine_decay) * state_on_ref["s"])
    state_off_ref["s"] = (rc.amacrine_decay * off
                          + (1 - rc.amacrine_decay) * state_off_ref["s"])

    inh_on = (state_on_ref["s"]
              + rc.global_weight * float(state_on_ref["s"].mean()))
    inh_off = (state_off_ref["s"]
               + rc.global_weight * float(state_off_ref["s"].mean()))
    gang_on = np.maximum(0.0, on - inh_on)
    gang_off = np.maximum(0.0, off - inh_off)
    return gang_on > tau, gang_off > tau


def build_configs(args):
    kernels = [int(k) for k in args.kernels.split(",") if k.strip()]
    Ds = [int(d) for d in args.pair_Ds.split(",") if d.strip()]
    configs = [("shipped_bipolar_dilate35", "shipped_dilate", 35, 0)]
    for k in kernels:
        configs.append((f"indiscrim_close@{k}", "close_full", k, 0))
        for D in Ds:
            configs.append(
                (f"paired_restricted_close@{k}_D{D}",
                 "close_paired", k, D))
    return configs


def process_config(kind, k, D,
                   active_bi, mask_on, mask_off,
                   frame_shape, pad, max_area_frac, post_min):
    if kind == "shipped_dilate":
        kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        base = cv2.dilate(active_bi, kern, iterations=1)
        return roi_union_from_mask(base, frame_shape, pad, max_area_frac,
                                   post_min)

    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(active_bi, cv2.MORPH_CLOSE, kern)

    if kind == "close_full":
        return roi_union_from_mask(closed, frame_shape, pad, max_area_frac,
                                   post_min)

    if kind == "close_paired":
        on8 = mask_on.astype(np.uint8) * 255
        off8 = mask_off.astype(np.uint8) * 255
        kd = cv2.getStructuringElement(cv2.MORPH_RECT, (D, D))
        on_d = cv2.dilate(on8, kd, iterations=1)
        off_d = cv2.dilate(off8, kd, iterations=1)
        paired = cv2.bitwise_and(on_d, off_d)
        # Keep original mask always; only accept closed additions where the
        # pixel lies inside a polarity-bracketed region.
        added = cv2.bitwise_and(closed, cv2.bitwise_not(active_bi))
        added_valid = cv2.bitwise_and(added, paired)
        base = cv2.bitwise_or(active_bi, added_valid)
        return roi_union_from_mask(base, frame_shape, pad, max_area_frac,
                                   post_min)

    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti", "davis"], default="kitti")
    ap.add_argument("--sequences", type=str, default="0019")
    ap.add_argument("--max-frames-per-seq", type=int, default=100)
    ap.add_argument("--kernels", type=str, default="35,45,55,75",
                    help="Closing kernel sizes.")
    ap.add_argument("--pair-Ds", type=str, default="15,25,35,55,85")
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--post-min-component-px", type=int, default=200)
    args = ap.parse_args()

    seqs = args.sequences.split(",")
    configs = build_configs(args)
    print(f"[48] item 3: paired vs indiscriminate closing on {seqs}")
    print(f"[48] configs: {len(configs)}  tau={args.tau} pad={args.pad}")

    rc = RetinaCore.golden_baseline()
    rc.threshold = args.tau
    state_on = {"s": None}; state_off = {"s": None}
    current_seq = None

    tp = {c[0]: 0 for c in configs}
    gt = {c[0]: 0 for c in configs}
    area_sum = {c[0]: 0.0 for c in configs}
    area_n = {c[0]: 0 for c in configs}

    frames = list(iter_pilot(args.dataset, seqs, args.max_frames_per_seq))
    for seq, _fi, img, gt_boxes in tqdm(frames, desc="frames", leave=False):
        if seq != current_seq:
            rc.reset_memory()
            state_on["s"] = None; state_off["s"] = None
            current_seq = seq

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out = rc.process_frame(gray)
        active_bi = (out["active_mask"].astype(np.uint8)) * 255
        mask_on, mask_off = polarity_masks(rc, gray, args.tau,
                                           state_on, state_off)
        H, W = gray.shape
        for name, kind, k, D in configs:
            roi = process_config(kind, k, D, active_bi, mask_on, mask_off,
                                 img.shape, args.pad, args.max_area_frac,
                                 args.post_min_component_px)
            area_sum[name] += area_pct(roi, W, H)
            area_n[name] += 1
            if roi is None:
                gt[name] += len(gt_boxes)
                continue
            for gb in gt_boxes:
                gt[name] += 1
                if iog_covered(gb, roi):
                    tp[name] += 1

    rows = []
    for name, kind, k, D in configs:
        rows.append({
            "config": name, "kind": kind, "kernel": k, "pair_D": D,
            "containment_%": (tp[name] / gt[name] * 100.0
                              if gt[name] else float("nan")),
            "mean_roi_area_%": (area_sum[name] / area_n[name]
                                if area_n[name] else float("nan")),
            "n_frames": area_n[name],
            "n_gt_objects": gt[name],
        })
    df = pd.DataFrame(rows).sort_values("mean_roi_area_%").reset_index(drop=True)

    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.sequences.replace(",", "_")
    out_p = out_dir / f"table_paired_vs_indiscrim_closing_{tag}.csv"
    df.to_csv(out_p, index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 88)
    print(f"ITEM 3 PARETO  sequences={seqs}")
    print("=" * 88)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # Verdict: at each closing kernel, does any paired variant dominate the
    # indiscriminate closing at that kernel?
    print("\n" + "=" * 88)
    print("DISCRIMINATIVE-WORK CHECK per closing kernel")
    print("=" * 88)
    passed_any = False
    for k in sorted(df[df["kind"] == "close_full"]["kernel"].unique()):
        indiscr = df[(df["kind"] == "close_full")
                     & (df["kernel"] == k)].iloc[0]
        cont_b, area_b = float(indiscr["containment_%"]), float(indiscr["mean_roi_area_%"])
        pairs = df[(df["kind"] == "close_paired") & (df["kernel"] == k)]
        # Dominance: containment >= indiscriminate AND area <= indiscriminate.
        dominators = pairs[(pairs["containment_%"] >= cont_b - 1e-9)
                           & (pairs["mean_roi_area_%"] <= area_b + 1e-9)
                           & ((pairs["containment_%"] > cont_b)
                              | (pairs["mean_roi_area_%"] < area_b))]
        best = pairs.loc[pairs["mean_roi_area_%"].idxmin()] if not pairs.empty else None
        print(f"  close@{k:3d}  indiscrim={cont_b:.2f}/{area_b:.2f}  "
              f"best paired: {best['config']} = {best['containment_%']:.2f}/"
              f"{best['mean_roi_area_%']:.2f}  "
              f"dominators={len(dominators)}")
        if len(dominators) > 0:
            passed_any = True

    print("\n" + "-" * 88)
    print(f"HEADLINE  paired closing dominates indiscriminate closing "
          f"anywhere? {'YES' if passed_any else 'NO'}")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
