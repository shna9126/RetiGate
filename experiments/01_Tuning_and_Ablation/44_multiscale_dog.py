#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/44_multiscale_dog.py

E3: Multi-scale DoG bank (independent IIR + inhibition per scale).

Now pilots on KITTI by default. Combines: per_scale, union_thresh,
max_gang, sum_gang, coarse_first.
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


def gaussian_size(sigma: float) -> int:
    n = int(round(sigma * 7))
    if n < 3:
        n = 3
    if n % 2 == 0:
        n += 1
    return n


class MultiScaleRetina:
    def __init__(self, scales, decay=0.1, global_weight=1.5, threshold=0.10):
        self.scales = list(scales)
        self.decay = decay
        self.global_weight = global_weight
        self.threshold = threshold
        self.kernels = []
        for sc, ss in self.scales:
            kc = cv2.getGaussianKernel(gaussian_size(sc), sc)
            ks = cv2.getGaussianKernel(gaussian_size(ss), ss)
            self.kernels.append((kc, ks))
        self.states = [None] * len(self.scales)
        self.prev_shape = None

    def reset(self):
        self.states = [None] * len(self.scales)
        self.prev_shape = None

    def process(self, gray):
        if self.prev_shape is not None and gray.shape != self.prev_shape:
            self.reset()
        self.prev_shape = gray.shape
        img = gray.astype(np.float32) / 255.0
        gangs, masks = [], []
        for i, (kc, ks) in enumerate(self.kernels):
            m_c = cv2.sepFilter2D(img, -1, kc, kc,
                                  borderType=cv2.BORDER_REFLECT)
            m_s = cv2.sepFilter2D(img, -1, ks, ks,
                                  borderType=cv2.BORDER_REFLECT)
            m_bi = np.abs(m_c - m_s)
            if self.states[i] is None:
                self.states[i] = np.zeros_like(m_bi)
            self.states[i] = (self.decay * m_bi
                              + (1 - self.decay) * self.states[i])
            inh = (self.states[i]
                   + self.global_weight * float(self.states[i].mean()))
            gang = np.maximum(0.0, m_bi - inh)
            gangs.append(gang)
            masks.append(gang > self.threshold)
        return gangs, masks


def combine_mask(name, gangs, masks, tau, which_scale):
    if name == "per_scale":
        return masks[which_scale].astype(np.uint8) * 255
    if name == "union_thresh":
        u = masks[0].astype(np.uint8)
        for m in masks[1:]:
            u = np.logical_or(u, m)
        return u.astype(np.uint8) * 255
    if name == "max_gang":
        return ((np.maximum.reduce(gangs) > tau).astype(np.uint8)) * 255
    if name == "sum_gang":
        return ((np.sum(gangs, axis=0) > tau).astype(np.uint8)) * 255
    if name == "coarse_first":
        for m in reversed(masks):
            if m.any():
                return m.astype(np.uint8) * 255
        return np.zeros_like(masks[0], dtype=np.uint8)
    raise ValueError(name)


def shipped_baseline_roi(retina, gray, frame_shape, dilate_k,
                        pad, max_area_frac, post_min_component_px):
    out = retina.process_frame(gray)
    active = (out["active_mask"].astype(np.uint8)) * 255
    if dilate_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
        active = cv2.dilate(active, k, iterations=1)
    return roi_union_from_mask(
        active, frame_shape, pad, max_area_frac, post_min_component_px)


def parse_scales(s):
    out = []
    for p in s.split(";"):
        p = p.strip()
        if not p:
            continue
        a, b = p.split(",")
        out.append((float(a), float(b)))
    return out


def build_configs(args, scales):
    configs = [("baseline_shipped_dilate35", "shipped", "", -1, 35)]
    combos = [c.strip() for c in args.combines.split(",") if c.strip()]
    for c in combos:
        if c == "per_scale":
            for i, (sc, ss) in enumerate(scales):
                configs.append((
                    f"scale{i}_sig{sc:g}-{ss:g}_dilate{args.dilate_k}",
                    "multiscale", "per_scale", i, args.dilate_k))
        else:
            configs.append((
                f"{c}_dilate{args.dilate_k}",
                "multiscale", c, -1, args.dilate_k))
    return configs


def run(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)

    scales = parse_scales(args.scales)
    configs = build_configs(args, scales)
    default_seqs, default_max_frames = pilot_defaults(args.dataset)
    seqs = args.sequences.split(",") if args.sequences else default_seqs
    max_frames = (args.max_frames_per_seq if args.max_frames_per_seq >= 0
                  else default_max_frames)

    print(f"[44] E3: multi-scale DoG (dataset={args.dataset})")
    print(f"[44] scales: {scales}")
    print(f"[44] sequences: {seqs}  max_frames_per_seq={max_frames}  "
          f"configs: {len(configs)}  tau={args.tau}")

    tp = {c[0]: 0 for c in configs}
    gt = {c[0]: 0 for c in configs}
    area_sum = {c[0]: 0.0 for c in configs}
    area_n = {c[0]: 0 for c in configs}
    per_seq_tp = {(s, c[0]): 0 for s in seqs for c in configs}
    per_seq_gt = {(s, c[0]): 0 for s in seqs for c in configs}
    per_seq_area_sum = {(s, c[0]): 0.0 for s in seqs for c in configs}
    per_seq_area_n = {(s, c[0]): 0 for s in seqs for c in configs}

    shipped_retina = RetinaCore.golden_baseline()
    shipped_retina.threshold = args.tau
    multiscale = MultiScaleRetina(scales, threshold=args.tau)
    current_seq = None

    need_multiscale = any(k == "multiscale" for _, k, _, _, _ in configs)

    frames = list(iter_pilot(args.dataset, seqs, max_frames))
    for seq, _fi, img, gt_boxes in tqdm(frames, desc="frames", leave=False):
        if seq != current_seq:
            shipped_retina.reset_memory()
            multiscale.reset()
            current_seq = seq
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape

        gangs = masks = None
        if need_multiscale:
            gangs, masks = multiscale.process(gray)

        for cname, kind, combine, idx, dk in configs:
            if kind == "shipped":
                roi = shipped_baseline_roi(
                    shipped_retina, gray, img.shape, dk,
                    args.pad, args.max_area_frac,
                    args.post_min_component_px)
            else:
                base = combine_mask(combine, gangs, masks, args.tau, idx)
                if dk > 1:
                    k = cv2.getStructuringElement(cv2.MORPH_RECT, (dk, dk))
                    base = cv2.dilate(base, k, iterations=1)
                roi = roi_union_from_mask(
                    base, img.shape, args.pad, args.max_area_frac,
                    args.post_min_component_px)
            per_seq_area_sum[(seq, cname)] += area_pct(roi, W, H)
            per_seq_area_n[(seq, cname)] += 1
            if roi is None:
                per_seq_gt[(seq, cname)] += len(gt_boxes)
                continue
            for gb in gt_boxes:
                per_seq_gt[(seq, cname)] += 1
                if iog_covered(gb, roi):
                    per_seq_tp[(seq, cname)] += 1

    per_seq_rows = []
    for seq in seqs:
        for cname, kind, combine, idx, dk in configs:
            tp[cname] += per_seq_tp[(seq, cname)]
            gt[cname] += per_seq_gt[(seq, cname)]
            area_sum[cname] += per_seq_area_sum[(seq, cname)]
            area_n[cname] += per_seq_area_n[(seq, cname)]
            per_seq_rows.append({
                "sequence": seq, "config": cname, "kind": kind,
                "combine": combine, "scale_idx": idx, "dilate_k": dk,
                "containment_%": (per_seq_tp[(seq, cname)]
                                  / per_seq_gt[(seq, cname)] * 100.0
                                  if per_seq_gt[(seq, cname)]
                                  else float("nan")),
                "mean_roi_area_%": (per_seq_area_sum[(seq, cname)]
                                    / per_seq_area_n[(seq, cname)]
                                    if per_seq_area_n[(seq, cname)]
                                    else float("nan")),
                "n_frames": per_seq_area_n[(seq, cname)],
                "n_gt_objects": per_seq_gt[(seq, cname)],
            })

    rows = []
    for cname, kind, combine, idx, dk in configs:
        rows.append({
            "config": cname, "kind": kind, "combine": combine,
            "scale_idx": idx, "dilate_k": dk,
            "containment_micro_%": (tp[cname] / gt[cname] * 100.0
                                    if gt[cname] else float("nan")),
            "mean_roi_area_%": (area_sum[cname] / area_n[cname]
                                if area_n[cname] else float("nan")),
            "n_frames": area_n[cname], "n_gt_objects": gt[cname],
        })
    df = pd.DataFrame(rows)

    shipped_row = df[df["kind"] == "shipped"]
    b_cont = float(shipped_row.iloc[0]["containment_micro_%"])
    b_area = float(shipped_row.iloc[0]["mean_roi_area_%"])
    ms = df[df["kind"] == "multiscale"].copy()
    verdict_rows = []
    shipped_pass = False

    if not ms.empty:
        m = ms[ms["containment_micro_%"] >= b_cont - 1e-9]
        if not m.empty:
            best = m.loc[m["mean_roi_area_%"].idxmin()]
            delta = b_area - best["mean_roi_area_%"]
            shipped_pass = bool(delta >= 10.0)
            verdict_rows.append({
                "comparison": f"beats shipped (cont>={b_cont:.2f}%)",
                "target_containment_%": b_cont,
                "target_area_%": b_area,
                "best_config": best["config"],
                "best_containment_%": best["containment_micro_%"],
                "best_area_%": best["mean_roi_area_%"],
                "area_delta_pp": delta, "passes_10pp": shipped_pass,
            })
        else:
            verdict_rows.append({
                "comparison": f"beats shipped (cont>={b_cont:.2f}%)",
                "target_containment_%": b_cont,
                "target_area_%": b_area,
                "best_config": None,
                "best_containment_%": float("nan"),
                "best_area_%": float("nan"),
                "area_delta_pp": float("nan"), "passes_10pp": False,
            })
        dominators = ms[
            (ms["containment_micro_%"] >= b_cont - 1e-9)
            & (ms["mean_roi_area_%"] <= b_area + 1e-9)
            & ((ms["containment_micro_%"] > b_cont)
               | (ms["mean_roi_area_%"] < b_area))
        ]
        verdict_rows.append({
            "comparison": "pareto-dominates shipped (any pp)",
            "target_containment_%": b_cont, "target_area_%": b_area,
            "best_config": (dominators["config"].iloc[0]
                            if not dominators.empty else None),
            "best_containment_%": (dominators["containment_micro_%"].iloc[0]
                                   if not dominators.empty
                                   else float("nan")),
            "best_area_%": (dominators["mean_roi_area_%"].iloc[0]
                            if not dominators.empty else float("nan")),
            "area_delta_pp": float("nan"),
            "passes_10pp": not dominators.empty,
        })
    verdict_df = pd.DataFrame(verdict_rows)

    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_pilot"
    df.to_csv(out_dir / f"table_multiscale_dog_pareto_{tag}.csv",
              index=False)
    pd.DataFrame(per_seq_rows).to_csv(
        out_dir / f"table_multiscale_dog_perseq_{tag}.csv", index=False)
    verdict_df.to_csv(
        out_dir / f"table_multiscale_dog_verdict_{tag}.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 80)
    print(f"E3 PARETO ({tag})")
    print("=" * 80)
    print(df[["config", "combine", "scale_idx", "dilate_k",
              "containment_micro_%", "mean_roi_area_%",
              "n_frames", "n_gt_objects"]]
          .sort_values("mean_roi_area_%")
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n" + "=" * 80)
    print("E3 KILL CRITERION")
    print("=" * 80)
    if verdict_df.empty:
        print("  (no multiscale configs to evaluate)")
    else:
        print(verdict_df.to_string(index=False,
                                   float_format=lambda x: f"{x:.2f}"))
    print(f"\n  vs shipped (>=10 pp area drop at matched cont): "
          f"{'PASS' if shipped_pass else 'FAIL'}")

    per_seq_df = pd.DataFrame(per_seq_rows)
    print("\n" + "=" * 80)
    print("PER-SEQUENCE BREAKDOWN")
    print("=" * 80)
    for seq in seqs:
        sub = per_seq_df[per_seq_df["sequence"] == seq]
        if sub.empty:
            continue
        print(f"\n[{seq}]")
        print(sub[["config", "containment_%", "mean_roi_area_%",
                    "n_gt_objects"]]
              .to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    return 0 if shipped_pass else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti", "davis"], default="kitti")
    ap.add_argument("--sequences", type=str, default="")
    ap.add_argument("--scales", type=str,
                    default="1.5,4.0;3.0,8.0;6.0,16.0;12.0,32.0")
    ap.add_argument("--combines", type=str,
                    default="per_scale,union_thresh,max_gang,sum_gang,coarse_first")
    ap.add_argument("--dilate-k", type=int, default=35)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--post-min-component-px", type=int, default=200)
    ap.add_argument("--max-frames-per-seq", type=int, default=-1)
    sys.exit(run(ap.parse_args()))
