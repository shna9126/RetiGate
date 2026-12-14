#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/45_local_contrast_gain.py

E4: local contrast gain control (divisive normalization by GaussianBlur
of m_bipolar). Now pilots on KITTI by default.

Kill criterion: beat shipped by >=10 pp area at matched containment.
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

from _pilot_common import (
    area_pct, iog_covered, iter_pilot, pilot_defaults,
    roi_union_from_mask,
)


class GainRetina:
    """Shipped stages 1-3 with optional divisive normalization on m_gang.

    normalize=False + tau=0.10 reproduces RetinaCore.golden_baseline (VOS
    off).
    """

    def __init__(self, decay=0.1, global_weight=1.5, tau=0.10,
                 normalize=False, sigma_frac=1.0/16.0, eps=1e-4):
        self.decay = decay
        self.global_weight = global_weight
        self.tau = tau
        self.normalize = normalize
        self.sigma_frac = sigma_frac
        self.eps = eps
        self.m_center_k1d = cv2.getGaussianKernel(9, 1.5)
        self.m_surround_k1d = cv2.getGaussianKernel(21, 4.0)
        self.state = None
        self.prev_shape = None

    def reset(self):
        self.state = None
        self.prev_shape = None

    def process(self, gray):
        if self.prev_shape is not None and gray.shape != self.prev_shape:
            self.reset()
        self.prev_shape = gray.shape
        img = gray.astype(np.float32) / 255.0
        m_c = cv2.sepFilter2D(img, -1, self.m_center_k1d, self.m_center_k1d,
                              borderType=cv2.BORDER_REFLECT)
        m_s = cv2.sepFilter2D(img, -1, self.m_surround_k1d,
                              self.m_surround_k1d,
                              borderType=cv2.BORDER_REFLECT)
        m_bi = np.abs(m_c - m_s)
        if self.state is None:
            self.state = np.zeros_like(m_bi)
        self.state = self.decay * m_bi + (1 - self.decay) * self.state
        inh = self.state + self.global_weight * float(self.state.mean())
        m_gang = np.maximum(0.0, m_bi - inh)
        if self.normalize:
            H, W = m_gang.shape
            sigma = max(1.0, self.sigma_frac * W)
            local = cv2.GaussianBlur(
                m_bi, (0, 0), sigmaX=sigma, sigmaY=sigma,
                borderType=cv2.BORDER_REFLECT)
            m_out = m_gang / (local + self.eps)
        else:
            m_out = m_gang
        return m_out > self.tau


def build_configs(args):
    configs = [("baseline_shipped_dilate35", False, 0.0, 0.10, 35)]
    sigmas = [float(x) for x in args.sigma_fracs.split(",") if x.strip()]
    taus = [float(x) for x in args.taus_norm.split(",") if x.strip()]
    for sf in sigmas:
        inv = 1.0 / sf if sf > 0 else 0.0
        sf_label = f"1_{int(round(inv))}" if inv > 1 else f"{sf:g}"
        for tau in taus:
            configs.append((
                f"gain_sf{sf_label}_tau{tau:g}_dilate{args.dilate_k}",
                True, sf, tau, args.dilate_k,
            ))
    return configs


def run(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)

    configs = build_configs(args)
    default_seqs, default_max_frames = pilot_defaults(args.dataset)
    seqs = args.sequences.split(",") if args.sequences else default_seqs
    max_frames = (args.max_frames_per_seq if args.max_frames_per_seq >= 0
                  else default_max_frames)

    print(f"[45] E4: local contrast gain (dataset={args.dataset})")
    print(f"[45] sequences: {seqs}  max_frames_per_seq={max_frames}  "
          f"configs: {len(configs)}  dilate_k={args.dilate_k} "
          f"eps={args.eps}")

    tp = {c[0]: 0 for c in configs}
    gt = {c[0]: 0 for c in configs}
    area_sum = {c[0]: 0.0 for c in configs}
    area_n = {c[0]: 0 for c in configs}
    per_seq_tp = {(s, c[0]): 0 for s in seqs for c in configs}
    per_seq_gt = {(s, c[0]): 0 for s in seqs for c in configs}
    per_seq_area_sum = {(s, c[0]): 0.0 for s in seqs for c in configs}
    per_seq_area_n = {(s, c[0]): 0 for s in seqs for c in configs}

    retinas = {}
    for cname, normalize, sf, tau, dk in configs:
        retinas[cname] = GainRetina(
            tau=tau, normalize=normalize, sigma_frac=sf, eps=args.eps)

    kdil = cv2.getStructuringElement(
        cv2.MORPH_RECT, (args.dilate_k, args.dilate_k))
    current_seq = None

    frames = list(iter_pilot(args.dataset, seqs, max_frames))
    for seq, _fi, img, gt_boxes in tqdm(frames, desc="frames", leave=False):
        if seq != current_seq:
            for r in retinas.values():
                r.reset()
            current_seq = seq
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        for cname, normalize, sf, tau, dk in configs:
            mask_bool = retinas[cname].process(gray)
            base = (mask_bool.astype(np.uint8)) * 255
            processed = cv2.dilate(base, kdil, iterations=1)
            roi = roi_union_from_mask(
                processed, img.shape, args.pad, args.max_area_frac,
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
        for cname, normalize, sf, tau, dk in configs:
            tp[cname] += per_seq_tp[(seq, cname)]
            gt[cname] += per_seq_gt[(seq, cname)]
            area_sum[cname] += per_seq_area_sum[(seq, cname)]
            area_n[cname] += per_seq_area_n[(seq, cname)]
            per_seq_rows.append({
                "sequence": seq, "config": cname, "normalize": normalize,
                "sigma_frac": sf, "tau": tau, "dilate_k": dk,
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
    for cname, normalize, sf, tau, dk in configs:
        rows.append({
            "config": cname, "normalize": normalize, "sigma_frac": sf,
            "tau": tau, "dilate_k": dk,
            "containment_micro_%": (tp[cname] / gt[cname] * 100.0
                                    if gt[cname] else float("nan")),
            "mean_roi_area_%": (area_sum[cname] / area_n[cname]
                                if area_n[cname] else float("nan")),
            "n_frames": area_n[cname], "n_gt_objects": gt[cname],
        })
    df = pd.DataFrame(rows)

    shipped_row = df[df["normalize"] == False]  # noqa: E712
    b_cont = float(shipped_row.iloc[0]["containment_micro_%"])
    b_area = float(shipped_row.iloc[0]["mean_roi_area_%"])
    norm = df[df["normalize"] == True].copy()  # noqa: E712
    verdict_rows = []
    shipped_pass = False

    if not norm.empty:
        m = norm[norm["containment_micro_%"] >= b_cont - 1e-9]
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
        dominators = norm[
            (norm["containment_micro_%"] >= b_cont - 1e-9)
            & (norm["mean_roi_area_%"] <= b_area + 1e-9)
            & ((norm["containment_micro_%"] > b_cont)
               | (norm["mean_roi_area_%"] < b_area))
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
    df.to_csv(out_dir / f"table_local_contrast_gain_pareto_{tag}.csv",
              index=False)
    pd.DataFrame(per_seq_rows).to_csv(
        out_dir / f"table_local_contrast_gain_perseq_{tag}.csv",
        index=False)
    verdict_df.to_csv(
        out_dir / f"table_local_contrast_gain_verdict_{tag}.csv",
        index=False)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 80)
    print(f"E4 PARETO ({tag}) — mean ROI area vs micro-containment")
    print("=" * 80)
    print(df[["config", "sigma_frac", "tau", "dilate_k",
              "containment_micro_%", "mean_roi_area_%",
              "n_frames", "n_gt_objects"]]
          .sort_values("mean_roi_area_%")
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n" + "=" * 80)
    print("E4 KILL CRITERION")
    print("=" * 80)
    if verdict_df.empty:
        print("  (no normalized configs to evaluate)")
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
    ap.add_argument("--sigma-fracs", type=str,
                    default="0.03125,0.0625,0.125,0.25,0.5",
                    help="sigma = sigma_frac * W. Defaults span W/32..W/2.")
    ap.add_argument("--taus-norm", type=str,
                    default="0.10,0.25,0.5,1.0,2.0,4.0")
    ap.add_argument("--dilate-k", type=int, default=35)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--post-min-component-px", type=int, default=200)
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--max-frames-per-seq", type=int, default=-1)
    sys.exit(run(ap.parse_args()))
