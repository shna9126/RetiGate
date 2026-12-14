#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/42_close_vs_dilate.py

E1 pilot: does morphological closing beat plain dilation on the
containment vs ROI-area Pareto frontier?

Now pilots on KITTI by default (--dataset kitti). Sequences: 0006
(moderate/working ~41.6% ROI), 0012 (stationary/low-retention 62.77%,
12.8% ROI), 0019 (dispersed foci, saturated ~100% ROI), 100 frames each.

Kill criterion: at matched containment against the shipped baseline
(dilate@35), closing must reduce mean ROI area by >=10 pp.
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

from _pilot_common import (
    area_pct, iog_covered, iter_pilot, pilot_defaults,
    roi_union_from_mask,
)


def apply_morph(mask_u8: np.ndarray, op: str, k: int) -> np.ndarray:
    if k <= 1:
        return mask_u8
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    if op == "dilate":
        return cv2.dilate(mask_u8, kernel, iterations=1)
    if op == "close":
        return cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    raise ValueError(f"Unknown op: {op}")


def build_configs(args) -> list[tuple[str, int]]:
    if args.kernels:
        kernels = [int(k) for k in args.kernels.split(",") if k.strip()]
    else:
        kernels = [25, 35, 45, 55, 75, 95, 125, 175, 225]
    ops = [o.strip() for o in args.ops.split(",") if o.strip()]
    for o in ops:
        if o not in {"dilate", "close"}:
            raise SystemExit(f"Unknown op: {o}")
    return [(op, k) for op in ops for k in kernels]


def run(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)

    configs = build_configs(args)
    default_seqs, default_max_frames = pilot_defaults(args.dataset)
    seqs = args.sequences.split(",") if args.sequences else default_seqs
    max_frames = (args.max_frames_per_seq if args.max_frames_per_seq >= 0
                  else default_max_frames)

    print(f"[42] E1: close vs dilate (dataset={args.dataset})")
    print(f"[42] sequences: {seqs}  max_frames_per_seq={max_frames}  "
          f"configs: {len(configs)}  tau={args.tau} pad={args.pad} "
          f"max_area_frac={args.max_area_frac}")
    print(f"[42] configs: {configs}")

    tp = {c: 0 for c in configs}
    gt = {c: 0 for c in configs}
    area_sum = {c: 0.0 for c in configs}
    area_n = {c: 0 for c in configs}
    per_seq_tp = {(s, c): 0 for s in seqs for c in configs}
    per_seq_gt = {(s, c): 0 for s in seqs for c in configs}
    per_seq_area_sum = {(s, c): 0.0 for s in seqs for c in configs}
    per_seq_area_n = {(s, c): 0 for s in seqs for c in configs}

    retina = RetinaCore.golden_baseline()
    retina.threshold = args.tau
    current_seq = None

    frames = list(iter_pilot(args.dataset, seqs, max_frames))
    for seq, _fi, img, gt_boxes in tqdm(frames, desc="frames", leave=False):
        if seq != current_seq:
            retina.reset_memory()
            current_seq = seq
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out = retina.process_frame(gray)
        active = (out["active_mask"].astype(np.uint8)) * 255
        H, W = gray.shape

        for cfg in configs:
            op, k = cfg
            processed = apply_morph(active, op, k)
            roi = roi_union_from_mask(
                processed, img.shape, args.pad,
                args.max_area_frac, args.post_min_component_px)
            per_seq_area_sum[(seq, cfg)] += area_pct(roi, W, H)
            per_seq_area_n[(seq, cfg)] += 1
            if roi is None:
                per_seq_gt[(seq, cfg)] += len(gt_boxes)
                continue
            for gb in gt_boxes:
                per_seq_gt[(seq, cfg)] += 1
                if iog_covered(gb, roi):
                    per_seq_tp[(seq, cfg)] += 1

    per_seq_rows = []
    for seq in seqs:
        for cfg in configs:
            tp[cfg] += per_seq_tp[(seq, cfg)]
            gt[cfg] += per_seq_gt[(seq, cfg)]
            area_sum[cfg] += per_seq_area_sum[(seq, cfg)]
            area_n[cfg] += per_seq_area_n[(seq, cfg)]
            per_seq_rows.append({
                "sequence": seq, "op": cfg[0], "kernel": cfg[1],
                "containment_%": (per_seq_tp[(seq, cfg)]
                                  / per_seq_gt[(seq, cfg)] * 100.0
                                  if per_seq_gt[(seq, cfg)]
                                  else float("nan")),
                "mean_roi_area_%": (per_seq_area_sum[(seq, cfg)]
                                    / per_seq_area_n[(seq, cfg)]
                                    if per_seq_area_n[(seq, cfg)]
                                    else float("nan")),
                "n_frames": per_seq_area_n[(seq, cfg)],
                "n_gt_objects": per_seq_gt[(seq, cfg)],
            })

    rows = []
    for cfg in configs:
        op, k = cfg
        rows.append({
            "op": op, "kernel": k,
            "containment_micro_%": (tp[cfg] / gt[cfg] * 100.0
                                    if gt[cfg] else float("nan")),
            "mean_roi_area_%": (area_sum[cfg] / area_n[cfg]
                                if area_n[cfg] else float("nan")),
            "n_frames": area_n[cfg], "n_gt_objects": gt[cfg],
        })
    df = pd.DataFrame(rows).sort_values(["op", "kernel"]).reset_index(
        drop=True)

    dilate_df = df[df["op"] == "dilate"].copy()
    close_df = df[df["op"] == "close"].copy()
    verdict_rows = []
    shipped_pass = False
    pareto_pass = False

    def _evaluate(label, bc, ba, bk, kind):
        nonlocal shipped_pass, pareto_pass
        matched = close_df[
            close_df["containment_micro_%"] >= bc - 1e-9]
        if matched.empty:
            verdict_rows.append({
                "comparison": label, "kind": kind,
                "dilate_kernel": bk,
                "baseline_containment_%": bc, "baseline_area_%": ba,
                "best_close_kernel": None,
                "best_close_containment_%": float("nan"),
                "best_close_area_%": float("nan"),
                "area_delta_pp": float("nan"), "passes_10pp": False,
            })
            return
        best = matched.loc[matched["mean_roi_area_%"].idxmin()]
        delta = ba - best["mean_roi_area_%"]
        passes = bool(delta >= 10.0)
        if kind == "shipped":
            shipped_pass = shipped_pass or passes
        elif kind == "pareto":
            pareto_pass = pareto_pass or passes
        verdict_rows.append({
            "comparison": label, "kind": kind, "dilate_kernel": bk,
            "baseline_containment_%": bc, "baseline_area_%": ba,
            "best_close_kernel": int(best["kernel"]),
            "best_close_containment_%": best["containment_micro_%"],
            "best_close_area_%": best["mean_roi_area_%"],
            "area_delta_pp": delta, "passes_10pp": passes,
        })

    if not dilate_df.empty and not close_df.empty:
        shipped = dilate_df[dilate_df["kernel"] == args.shipped_kernel]
        if not shipped.empty:
            r = shipped.iloc[0]
            _evaluate(f"dilate@{args.shipped_kernel}",
                      r["containment_micro_%"], r["mean_roi_area_%"],
                      int(r["kernel"]), "shipped")
        drecords = dilate_df.to_dict("records")
        for r in drecords:
            dominated = False
            for s in drecords:
                if s is r:
                    continue
                if (s["containment_micro_%"] >= r["containment_micro_%"]
                        and s["mean_roi_area_%"] <= r["mean_roi_area_%"]
                        and (s["containment_micro_%"]
                             > r["containment_micro_%"]
                             or s["mean_roi_area_%"]
                             < r["mean_roi_area_%"])):
                    dominated = True
                    break
            if not dominated:
                _evaluate(f"dilate@{int(r['kernel'])}",
                          r["containment_micro_%"],
                          r["mean_roi_area_%"],
                          int(r["kernel"]), "pareto")

    verdict_df = pd.DataFrame(verdict_rows)

    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_pilot"
    df.to_csv(out_dir / f"table_close_vs_dilate_pareto_{tag}.csv",
              index=False)
    pd.DataFrame(per_seq_rows).to_csv(
        out_dir / f"table_close_vs_dilate_perseq_{tag}.csv", index=False)
    verdict_df.to_csv(
        out_dir / f"table_close_vs_dilate_verdict_{tag}.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 80)
    print(f"E1 PARETO ({tag}) — mean ROI area vs micro-containment")
    print("=" * 80)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n" + "=" * 80)
    print("E1 KILL CRITERION (>=10 pp area drop at matched containment)")
    print("=" * 80)
    if verdict_df.empty:
        print("  (insufficient configs to evaluate)")
    else:
        print(verdict_df.to_string(index=False,
                                   float_format=lambda x: f"{x:.2f}"))
    print(f"\n  vs shipped baseline: {'PASS' if shipped_pass else 'FAIL'}")
    print(f"  vs dilate Pareto:    {'PASS' if pareto_pass else 'FAIL'}")

    per_seq_df = pd.DataFrame(per_seq_rows)
    print("\n" + "=" * 80)
    print("PER-SEQUENCE BREAKDOWN")
    print("=" * 80)
    for seq in seqs:
        sub = per_seq_df[per_seq_df["sequence"] == seq]
        if sub.empty:
            continue
        print(f"\n[{seq}]")
        print(sub[["op", "kernel", "containment_%",
                    "mean_roi_area_%", "n_gt_objects"]]
              .to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    return 0 if shipped_pass else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti", "davis"], default="kitti")
    ap.add_argument("--sequences", type=str, default="")
    ap.add_argument("--kernels", type=str, default="")
    ap.add_argument("--ops", type=str, default="dilate,close")
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--post-min-component-px", type=int, default=200)
    ap.add_argument("--shipped-kernel", type=int, default=35)
    ap.add_argument("--max-frames-per-seq", type=int, default=-1,
                    help="-1 = dataset default. 0 = no cap.")
    sys.exit(run(ap.parse_args()))
