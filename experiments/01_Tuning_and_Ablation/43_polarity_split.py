#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/43_polarity_split.py

E2: ON/OFF pathway split with polarity-paired extent recovery.

Now pilots on KITTI by default. Paired formulation:
  paired = dilate(mask_on, D) & dilate(mask_off, D).

Ablations (from the E2 attachment): on_only, off_only, union_unpaired,
paired (D swept). Kill criterion: paired must beat unpaired closing
(E1) and, ideally, dominate the shipped baseline on the Pareto.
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


class PolarityRetina:
    """Signed-DoG variant with independent per-pathway IIR + inhibition."""

    def __init__(self, decay=0.1, global_weight=1.5, threshold=0.10):
        self.decay = decay
        self.global_weight = global_weight
        self.threshold = threshold
        self.m_center_k1d = cv2.getGaussianKernel(9, 1.5)
        self.m_surround_k1d = cv2.getGaussianKernel(21, 4.0)
        self.state_on = None
        self.state_off = None
        self.prev_shape = None

    def reset(self):
        self.state_on = None
        self.state_off = None
        self.prev_shape = None

    def process(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.prev_shape is not None and gray.shape != self.prev_shape:
            self.reset()
        self.prev_shape = gray.shape
        img = gray.astype(np.float32) / 255.0
        m_c = cv2.sepFilter2D(img, -1, self.m_center_k1d, self.m_center_k1d,
                              borderType=cv2.BORDER_REFLECT)
        m_s = cv2.sepFilter2D(img, -1, self.m_surround_k1d,
                              self.m_surround_k1d,
                              borderType=cv2.BORDER_REFLECT)
        dog = m_c - m_s
        on = np.maximum(0.0, dog)
        off = np.maximum(0.0, -dog)
        if self.state_on is None:
            self.state_on = np.zeros_like(on)
            self.state_off = np.zeros_like(off)
        self.state_on = self.decay * on + (1 - self.decay) * self.state_on
        self.state_off = self.decay * off + (1 - self.decay) * self.state_off
        inh_on = (self.state_on + self.global_weight
                  * float(self.state_on.mean()))
        inh_off = (self.state_off + self.global_weight
                   * float(self.state_off.mean()))
        gang_on = np.maximum(0.0, on - inh_on)
        gang_off = np.maximum(0.0, off - inh_off)
        return gang_on > self.threshold, gang_off > self.threshold


def variant_mask(name: str, mask_on, mask_off, dilate_k, pair_D):
    on8 = mask_on.astype(np.uint8) * 255
    off8 = mask_off.astype(np.uint8) * 255
    if name == "on_only":
        base = on8
    elif name == "off_only":
        base = off8
    elif name == "union_unpaired":
        base = cv2.max(on8, off8)
    elif name == "paired":
        kd = cv2.getStructuringElement(cv2.MORPH_RECT, (pair_D, pair_D))
        on_d = cv2.dilate(on8, kd, iterations=1)
        off_d = cv2.dilate(off8, kd, iterations=1)
        base = cv2.bitwise_and(on_d, off_d)
    else:
        raise ValueError(name)
    if dilate_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
        base = cv2.dilate(base, k, iterations=1)
    return base


def shipped_baseline_roi(retina, gray, frame_shape, dilate_k,
                        pad, max_area_frac, post_min_component_px):
    out = retina.process_frame(gray)
    active = (out["active_mask"].astype(np.uint8)) * 255
    if dilate_k > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilate_k, dilate_k))
        active = cv2.dilate(active, k, iterations=1)
    return roi_union_from_mask(
        active, frame_shape, pad, max_area_frac, post_min_component_px)


def build_configs(args):
    Ds = [int(d) for d in args.pair_Ds.split(",") if d.strip()]
    configs = []
    v = args.variants
    if "shipped" in v:
        configs.append(("baseline_shipped_dilate35", "shipped", 35, 0))
    if "on_only" in v:
        configs.append(("on_only_dilate35", "on_only", 35, 0))
    if "off_only" in v:
        configs.append(("off_only_dilate35", "off_only", 35, 0))
    if "union_unpaired" in v:
        configs.append(("union_unpaired_dilate35", "union_unpaired", 35, 0))
    if "paired" in v:
        for D in Ds:
            configs.append((f"paired_D{D}_dilate0", "paired", 0, D))
            if args.paired_post_dilate > 1:
                pk = args.paired_post_dilate
                configs.append((f"paired_D{D}_dilate{pk}", "paired", pk, D))
    return configs


def run(args):
    cv2.setRNGSeed(0)
    np.random.seed(0)

    configs = build_configs(args)
    default_seqs, default_max_frames = pilot_defaults(args.dataset)
    seqs = args.sequences.split(",") if args.sequences else default_seqs
    max_frames = (args.max_frames_per_seq if args.max_frames_per_seq >= 0
                  else default_max_frames)

    print(f"[43] E2: ON/OFF split + polarity-paired extent "
          f"(dataset={args.dataset})")
    print(f"[43] sequences: {seqs}  max_frames_per_seq={max_frames}  "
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
    polar = PolarityRetina(threshold=args.tau)
    current_seq = None

    need_shipped = any(v == "shipped" for _, v, _, _ in configs)
    need_polar = any(v != "shipped" for _, v, _, _ in configs)

    frames = list(iter_pilot(args.dataset, seqs, max_frames))
    for seq, _fi, img, gt_boxes in tqdm(frames, desc="frames", leave=False):
        if seq != current_seq:
            shipped_retina.reset_memory()
            polar.reset()
            current_seq = seq
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape

        mask_on = mask_off = None
        if need_polar:
            mask_on, mask_off = polar.process(gray)

        for cname, variant, dk, D in configs:
            if variant == "shipped":
                roi = shipped_baseline_roi(
                    shipped_retina, gray, img.shape, dk,
                    args.pad, args.max_area_frac,
                    args.post_min_component_px)
            else:
                processed = variant_mask(variant, mask_on, mask_off, dk, D)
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
        for cname, variant, dk, D in configs:
            tp[cname] += per_seq_tp[(seq, cname)]
            gt[cname] += per_seq_gt[(seq, cname)]
            area_sum[cname] += per_seq_area_sum[(seq, cname)]
            area_n[cname] += per_seq_area_n[(seq, cname)]
            per_seq_rows.append({
                "sequence": seq, "config": cname, "variant": variant,
                "dilate_k": dk, "pair_D": D,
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
    for cname, variant, dk, D in configs:
        rows.append({
            "config": cname, "variant": variant,
            "dilate_k": dk, "pair_D": D,
            "containment_micro_%": (tp[cname] / gt[cname] * 100.0
                                    if gt[cname] else float("nan")),
            "mean_roi_area_%": (area_sum[cname] / area_n[cname]
                                if area_n[cname] else float("nan")),
            "n_frames": area_n[cname], "n_gt_objects": gt[cname],
        })
    df = pd.DataFrame(rows)

    shipped_row = df[df["variant"] == "shipped"]
    b_cont = (float(shipped_row.iloc[0]["containment_micro_%"])
              if not shipped_row.empty else float("nan"))
    b_area = (float(shipped_row.iloc[0]["mean_roi_area_%"])
              if not shipped_row.empty else float("nan"))

    non_shipped = df[df["variant"] != "shipped"].copy()
    verdict_rows = []
    shipped_pass = False

    if not non_shipped.empty and not np.isnan(b_cont):
        m2 = non_shipped[
            non_shipped["containment_micro_%"] >= b_cont - 1e-9]
        if not m2.empty:
            best = m2.loc[m2["mean_roi_area_%"].idxmin()]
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
                "target_containment_%": b_cont, "target_area_%": b_area,
                "best_config": None,
                "best_containment_%": float("nan"),
                "best_area_%": float("nan"),
                "area_delta_pp": float("nan"), "passes_10pp": False,
            })
    verdict_df = pd.DataFrame(verdict_rows)

    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.dataset}_pilot"
    df.to_csv(out_dir / f"table_polarity_split_pareto_{tag}.csv",
              index=False)
    pd.DataFrame(per_seq_rows).to_csv(
        out_dir / f"table_polarity_split_perseq_{tag}.csv", index=False)
    verdict_df.to_csv(
        out_dir / f"table_polarity_split_verdict_{tag}.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 80)
    print(f"E2 PARETO ({tag})")
    print("=" * 80)
    print(df[["config", "variant", "dilate_k", "pair_D",
              "containment_micro_%", "mean_roi_area_%",
              "n_frames", "n_gt_objects"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\n" + "=" * 80)
    print("E2 KILL CRITERION")
    print("=" * 80)
    if verdict_df.empty:
        print("  (no non-shipped configs to evaluate)")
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
    ap.add_argument("--variants", type=str,
                    default="shipped,on_only,off_only,union_unpaired,paired")
    ap.add_argument("--pair-Ds", type=str, default="15,25,35,55,85,125")
    ap.add_argument("--paired-post-dilate", type=int, default=15)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--pad", type=int, default=40)
    ap.add_argument("--max-area-frac", type=float, default=0.10)
    ap.add_argument("--post-min-component-px", type=int, default=200)
    ap.add_argument("--max-frames-per-seq", type=int, default=-1)
    sys.exit(run(ap.parse_args()))
