#!/usr/bin/env python3
"""
experiments/01_Tuning_and_Ablation/46_channel_cost_accounting.py

E5 — Parallel-channel cost accounting.

Not a mechanism, a MEASUREMENT. The retina's efficiency principle: the
expensive stage (DoG + temporal integration) can be shared across many
readouts. Same-scale ON/OFF is a true split (one DoG, two half-wave
rectifiers). Additional scales pay for another DoG each, but not for
another image load / rectifier / mask op.

Configs:
  n1  : shipped bipolar |DoG| at (1.5, 4)         — RetinaCore path.
  n2  : ON/OFF split at 1 scale (1.5, 4)          — 1 DoG, 2 states.
  n4  : ON/OFF × 2 scales {(1.5,4), (3,8)}        — 2 DoGs, 4 states.
  n8  : ON/OFF × 4 scales {(1.5,4)..(12,32)}      — 4 DoGs, 8 states.

Measured per config on the KITTI failure-mode pilot (0006/0012/0019,
100 frames each, warmup skipped): mean / p50 / p95 per-frame time,
plus a phase breakdown (input, DoG, split, temporal, inhibit+threshold).
Reports marginal ms/channel and cost multiplier vs n1.

CPU-only, single-threaded is what the deployment target uses; we set
cv2 threads to 1 to keep the measurement stable.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parents[2]))
sys.path.append(str(Path(__file__).resolve().parent))
from retigate import RetinaCore
from _pilot_common import (  # type: ignore
    pilot_defaults, sequence_frame_paths, load_frame,
)

DEFAULT_SCALES_8 = [(1.5, 4.0), (3.0, 8.0), (6.0, 16.0), (12.0, 32.0)]


def gauss_size(sigma: float) -> int:
    n = int(round(sigma * 7))
    if n < 3:
        n = 3
    if n % 2 == 0:
        n += 1
    return n


class ExtendedRetina:
    """N-scale x N-pair ON/OFF readouts on a shared DoG-per-scale front end.

    ``pairs_per_scale`` lets us decouple the two costs the retina argument
    conflates: adding scales pays another DoG (which itself scales with
    sigma), while adding readout pairs on an existing DoG only pays for
    extra temporal state + inhibition + threshold ops. Multiple pairs at
    the same scale are redundant on their own, but they give a clean
    measurement of the "extra readout is nearly free" claim.
    """

    def __init__(self, scales, decay: float = 0.1,
                 global_weight: float = 1.5, threshold: float = 0.10,
                 pairs_per_scale: int = 1):
        self.scales = list(scales)
        self.pairs_per_scale = int(pairs_per_scale)
        self.decay = decay
        self.global_weight = global_weight
        self.threshold = threshold
        self.kernels = [
            (cv2.getGaussianKernel(gauss_size(sc), sc),
             cv2.getGaussianKernel(gauss_size(ss), ss))
            for sc, ss in self.scales
        ]
        # state[scale_i][pair_j][polarity], polarity in {"on","off"}
        self.states = [
            [{"on": None, "off": None} for _ in range(self.pairs_per_scale)]
            for _ in range(len(self.scales))
        ]
        self.prev_shape = None

    def reset(self):
        self.states = [
            [{"on": None, "off": None} for _ in range(self.pairs_per_scale)]
            for _ in range(len(self.scales))
        ]
        self.prev_shape = None

    def process_timed(self, gray):
        if self.prev_shape is not None and gray.shape != self.prev_shape:
            self.reset()
        self.prev_shape = gray.shape

        t0 = time.perf_counter()
        img = gray.astype(np.float32) / 255.0
        t1 = time.perf_counter()

        # DoG per scale (shared across pairs at that scale).
        dogs = []
        for kc, ks in self.kernels:
            m_c = cv2.sepFilter2D(img, -1, kc, kc,
                                  borderType=cv2.BORDER_REFLECT)
            m_s = cv2.sepFilter2D(img, -1, ks, ks,
                                  borderType=cv2.BORDER_REFLECT)
            dogs.append(m_c - m_s)
        t2 = time.perf_counter()

        # Split ON/OFF once per scale.
        ons = [np.maximum(0.0, d) for d in dogs]
        offs = [np.maximum(0.0, -d) for d in dogs]
        t3 = time.perf_counter()

        # Per-channel leaky IIR (pairs_per_scale independent copies).
        for i in range(len(self.scales)):
            for j in range(self.pairs_per_scale):
                st = self.states[i][j]
                if st["on"] is None:
                    st["on"] = np.zeros_like(ons[i])
                    st["off"] = np.zeros_like(offs[i])
                st["on"] = (self.decay * ons[i]
                            + (1 - self.decay) * st["on"])
                st["off"] = (self.decay * offs[i]
                             + (1 - self.decay) * st["off"])
        t4 = time.perf_counter()

        # Inhibition + threshold per channel.
        n_channels = 0
        for i in range(len(self.scales)):
            for j in range(self.pairs_per_scale):
                st = self.states[i][j]
                inh_on = st["on"] + self.global_weight * float(st["on"].mean())
                inh_off = st["off"] + self.global_weight * float(st["off"].mean())
                _mask_on = (np.maximum(0.0, ons[i] - inh_on) > self.threshold)
                _mask_off = (np.maximum(0.0, offs[i] - inh_off) > self.threshold)
                n_channels += 2
        t5 = time.perf_counter()

        return {
            "t_prep_ms":     (t1 - t0) * 1e3,
            "t_dog_ms":      (t2 - t1) * 1e3,
            "t_split_ms":    (t3 - t2) * 1e3,
            "t_temporal_ms": (t4 - t3) * 1e3,
            "t_inh_thr_ms":  (t5 - t4) * 1e3,
            "t_total_ms":    (t5 - t0) * 1e3,
            "n_channels":    n_channels,
        }


def time_shipped_bipolar(retina: RetinaCore, gray):
    """Time the shipped n=1 path (|DoG|, single state) with a phase split."""
    t0 = time.perf_counter()
    img = gray.astype(np.float32) / 255.0
    t1 = time.perf_counter()
    m_c = cv2.sepFilter2D(img, -1, retina.m_center_k1d,
                          retina.m_center_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(img, -1, retina.m_surround_k1d,
                          retina.m_surround_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_bipolar = np.abs(m_c - m_s)
    t2 = time.perf_counter()

    if retina.amacrine_state is None or retina.amacrine_state.shape != m_bipolar.shape:
        retina.amacrine_state = np.zeros_like(m_bipolar)
    retina.amacrine_state = (retina.amacrine_decay * m_bipolar
                             + (1 - retina.amacrine_decay)
                             * retina.amacrine_state)
    t3 = time.perf_counter()

    inh = retina.amacrine_state + retina.global_weight * float(
        retina.amacrine_state.mean())
    _gang = np.maximum(0.0, m_bipolar - inh)
    _mask = _gang > retina.threshold
    t4 = time.perf_counter()

    return {
        "t_prep_ms":     (t1 - t0) * 1e3,
        "t_dog_ms":      (t2 - t1) * 1e3,
        "t_split_ms":    0.0,
        "t_temporal_ms": (t3 - t2) * 1e3,
        "t_inh_thr_ms":  (t4 - t3) * 1e3,
        "t_total_ms":    (t4 - t0) * 1e3,
        "n_channels":    1,
    }


def build_configs(args):
    scales_all = DEFAULT_SCALES_8
    # Each config: (name, kind, scales, pairs_per_scale).
    return [
        ("n1_shipped_|DoG|_1x(1.5,4)",       "shipped",  scales_all[:1], 1),
        ("n2_onoff_1x(1.5,4)",               "extended", scales_all[:1], 1),
        # SAME-scale scaling: extra readout pairs on one DoG. Isolates the
        # per-channel cost from the per-scale (DoG) cost.
        ("n4_same_scale_1x(1.5,4)_x2pairs",  "extended", scales_all[:1], 2),
        ("n8_same_scale_1x(1.5,4)_x4pairs",  "extended", scales_all[:1], 4),
        # MULTI-scale scaling: each scale adds a full DoG.
        ("n4_multiscale_2x(1.5,4)+(3,8)",    "extended", scales_all[:2], 1),
        ("n8_multiscale_4x_full_bank",       "extended", scales_all[:4], 1),
    ]


def run(args):
    cv2.setNumThreads(args.cv2_threads)
    cv2.setRNGSeed(0)
    np.random.seed(0)

    seqs, max_frames = pilot_defaults(args.dataset)
    if args.max_frames_per_seq > 0:
        max_frames = args.max_frames_per_seq

    configs = build_configs(args)
    print(f"[46] E5: parallel-channel cost accounting  dataset={args.dataset}")
    print(f"[46] sequences: {seqs}  frames_per_seq<={max_frames}  "
          f"warmup={args.warmup}  cv2_threads={args.cv2_threads}")
    for name, kind, scales, pps in configs:
        print(f"[46]   - {name}  kind={kind} scales={scales} "
              f"pairs_per_scale={pps}")

    per_frame_rows = []
    for name, kind, scales, pps in configs:
        if kind == "shipped":
            retina = RetinaCore.golden_baseline()
        else:
            retina = ExtendedRetina(scales, pairs_per_scale=pps)

        for seq in tqdm(seqs, desc=name, leave=False):
            if kind == "shipped":
                retina.reset_memory()
            else:
                retina.reset()

            paths = sequence_frame_paths(args.dataset, seq)
            if max_frames > 0:
                paths = paths[:max_frames]

            for idx, p in enumerate(paths):
                img = load_frame(p)
                if img is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                if kind == "shipped":
                    t = time_shipped_bipolar(retina, gray)
                else:
                    t = retina.process_timed(gray)

                if idx < args.warmup:
                    continue
                row = {
                    "config": name,
                    "sequence": seq,
                    "frame": idx,
                    **t,
                }
                per_frame_rows.append(row)

    df_frames = pd.DataFrame(per_frame_rows)
    if df_frames.empty:
        raise SystemExit("[46] no measurements captured")

    # Aggregate per-config summary.
    summary_rows = []
    n1_median = None
    for name, kind, scales, pps in configs:
        sub = df_frames[df_frames["config"] == name]
        summ = {
            "config": name,
            "n_channels": int(sub["n_channels"].iloc[0]),
            "n_frames": int(len(sub)),
            "mean_ms":  float(sub["t_total_ms"].mean()),
            "p50_ms":   float(sub["t_total_ms"].median()),
            "p95_ms":   float(sub["t_total_ms"].quantile(0.95)),
            "min_ms":   float(sub["t_total_ms"].min()),
            "max_ms":   float(sub["t_total_ms"].max()),
            "std_ms":   float(sub["t_total_ms"].std(ddof=0)),
            "dog_ms_mean":       float(sub["t_dog_ms"].mean()),
            "temporal_ms_mean":  float(sub["t_temporal_ms"].mean()),
            "inh_thr_ms_mean":   float(sub["t_inh_thr_ms"].mean()),
            "split_ms_mean":     float(sub["t_split_ms"].mean()),
            "prep_ms_mean":      float(sub["t_prep_ms"].mean()),
        }
        if kind == "shipped":
            n1_median = summ["p50_ms"]
        summary_rows.append(summ)

    for row in summary_rows:
        row["ms_per_channel"] = row["p50_ms"] / row["n_channels"]
        row["multiplier_vs_n1"] = (row["p50_ms"] / n1_median
                                   if n1_median else float("nan"))

    df_summary = pd.DataFrame(summary_rows)

    # Marginal cost between adjacent configs.
    df_summary = df_summary.sort_values("n_channels").reset_index(drop=True)
    marginals = []
    for i in range(1, len(df_summary)):
        prev = df_summary.iloc[i - 1]
        cur = df_summary.iloc[i]
        d_ch = cur["n_channels"] - prev["n_channels"]
        d_ms = cur["p50_ms"] - prev["p50_ms"]
        marginals.append({
            "from": prev["config"],
            "to": cur["config"],
            "delta_channels": int(d_ch),
            "delta_p50_ms": float(d_ms),
            "ms_per_added_channel": float(d_ms / d_ch) if d_ch else float("nan"),
        })
    df_marg = pd.DataFrame(marginals)

    out_dir = Path("results/04_Ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.dataset
    frames_p = out_dir / f"table_channel_cost_frames_{tag}.csv"
    summary_p = out_dir / f"table_channel_cost_summary_{tag}.csv"
    marg_p = out_dir / f"table_channel_cost_marginals_{tag}.csv"
    df_frames.to_csv(frames_p, index=False)
    df_summary.to_csv(summary_p, index=False)
    df_marg.to_csv(marg_p, index=False)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 96)
    print(f"E5 SUMMARY ({tag}) — sensing-stage per-frame time")
    print("=" * 96)
    print(df_summary[[
        "config", "n_channels", "n_frames",
        "p50_ms", "mean_ms", "p95_ms",
        "ms_per_channel", "multiplier_vs_n1",
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 96)
    print(f"E5 PHASE BREAKDOWN ({tag}) — mean per-frame time by stage")
    print("=" * 96)
    print(df_summary[[
        "config", "prep_ms_mean", "dog_ms_mean",
        "split_ms_mean", "temporal_ms_mean", "inh_thr_ms_mean",
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 96)
    print("E5 MARGINAL COST (adjacent configs)")
    print("=" * 96)
    print(df_marg.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    n1 = df_summary[df_summary["n_channels"] == 1].iloc[0]
    ss8 = df_summary[df_summary["config"].str.contains("n8_same_scale")]
    ms8 = df_summary[df_summary["config"].str.contains("n8_multiscale")]
    print("\n" + "-" * 96)
    print(f"HEADLINE  n1 (shipped) = {n1['p50_ms']:.3f} ms")
    if not ss8.empty:
        r = ss8.iloc[0]
        print(f"          n8 SAME-SCALE  = {r['p50_ms']:.3f} ms  "
              f"(x{r['p50_ms']/n1['p50_ms']:.2f} for 8x readouts, "
              f"{r['ms_per_channel']:.3f} ms/ch = "
              f"{r['ms_per_channel']/n1['ms_per_channel']*100:.0f}% of n1)")
    if not ms8.empty:
        r = ms8.iloc[0]
        print(f"          n8 MULTI-SCALE = {r['p50_ms']:.3f} ms  "
              f"(x{r['p50_ms']/n1['p50_ms']:.2f} for 8x readouts, "
              f"{r['ms_per_channel']:.3f} ms/ch = "
              f"{r['ms_per_channel']/n1['ms_per_channel']*100:.0f}% of n1) "
              "-- coarse DoG dominates.")

    print(f"\nSaved -> {frames_p}")
    print(f"Saved -> {summary_p}")
    print(f"Saved -> {marg_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["kitti", "davis"], default="kitti")
    ap.add_argument("--max-frames-per-seq", type=int, default=0,
                    help="Override dataset default cap.")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--cv2-threads", type=int, default=1,
                    help="Single-threaded is the deployment target and gives "
                         "the cleanest measurement.")
    run(ap.parse_args())
