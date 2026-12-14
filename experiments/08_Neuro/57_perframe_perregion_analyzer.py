#!/usr/bin/env python3
"""
experiments/08_Neuro/57_perframe_perregion_analyzer.py

Consumes results/07_Neuro/table_perframe_perregion_<val7|test14>.csv and
compares three switch granularities:

  * per-sequence: median residual over all frames in a sequence -> one op
  * per-frame:    that frame's median residual                  -> one op
  * per-region:   per-block residual field, pixel-wise composition
                  (already computed at tau=0.30 in the CSV)

For per-sequence and per-frame, we sweep tau_switch on val and apply the
winner to test. Baselines: always-dilate, always-close.

Score used for val selection: cont - alpha*area  (alpha configurable).
Publishes results at alpha=1.0 by default.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
VAL_CSV = REPO / "results/07_Neuro/table_perframe_perregion_val7.csv"
TEST_CSV = REPO / "results/07_Neuro/table_perframe_perregion_test14.csv"


def load(path):
    df = pd.read_csv(path)
    df["sequence"] = df["sequence"].astype(str).str.zfill(4)
    return df


def aggregate_op(df, op: str):
    """Aggregate a fixed op across frames.
    cont_micro = TP/GT total; area = mean over frames of area_%."""
    tp = int(df[f"tp_{op}"].sum())
    gt = int(df["gt_count"].sum())
    area = float(df[f"area_{op}_%"].mean())
    return {"cont_%": (tp / gt * 100.0) if gt else float("nan"),
            "area_%": area, "n_frames": int(len(df)), "gt": gt}


def aggregate_perreg_tau(df, tau_val):
    """Aggregate per-region output for a specific tau (columns
    tp_perreg_t<tau>, area_perreg_t<tau>_%)."""
    key_tp = f"tp_perreg_t{tau_val:g}"
    key_area = f"area_perreg_t{tau_val:g}_%"
    if key_tp not in df.columns:
        return None
    tp = int(df[key_tp].sum())
    gt = int(df["gt_count"].sum())
    area = float(df[key_area].mean())
    return {"cont_%": (tp / gt * 100.0) if gt else float("nan"),
            "area_%": area, "n_frames": int(len(df)), "gt": gt,
            "tau": float(tau_val)}


def per_sequence_switch(df, tau: float):
    """Per-sequence: median residual over sequence, pick op."""
    seq_medians = df.groupby("sequence")["median_residual_px"].median()
    chosen_op = {s: ("close" if r >= tau else "dilate")
                 for s, r in seq_medians.items()}
    tp_total, gt_total, areas, n_close_seq = 0, 0, [], 0
    for seq, sub in df.groupby("sequence"):
        op = chosen_op[seq]
        tp_total += int(sub[f"tp_{op}"].sum())
        gt_total += int(sub["gt_count"].sum())
        areas.extend(sub[f"area_{op}_%"].tolist())
        if op == "close":
            n_close_seq += 1
    return {"cont_%": (tp_total / gt_total * 100.0) if gt_total else float("nan"),
            "area_%": float(np.mean(areas)) if areas else float("nan"),
            "n_frames": int(len(df)), "n_close_seq": int(n_close_seq),
            "gt": int(gt_total)}


def per_frame_switch(df, tau: float):
    """Per-frame: this frame's median residual picks the op."""
    m = df.copy()
    m["op"] = np.where(m["median_residual_px"] >= tau, "close", "dilate")
    m["tp"] = np.where(m["op"] == "close", m["tp_close"], m["tp_dilate"])
    m["area"] = np.where(m["op"] == "close",
                         m["area_close_%"], m["area_dilate_%"])
    tp = int(m["tp"].sum())
    gt = int(m["gt_count"].sum())
    return {"cont_%": (tp / gt * 100.0) if gt else float("nan"),
            "area_%": float(m["area"].mean()),
            "n_frames": int(len(m)),
            "n_close_frames": int((m["op"] == "close").sum()),
            "gt": gt}


def sweep(df, taus, kind, alpha):
    rows = []
    for t in taus:
        if kind == "per_sequence":
            agg = per_sequence_switch(df, t)
        elif kind == "per_frame":
            agg = per_frame_switch(df, t)
        else:
            raise ValueError(kind)
        agg["tau"] = t
        agg["score"] = agg["cont_%"] - alpha * agg["area_%"]
        rows.append(agg)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", type=str,
                    default="0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.50,0.70,0.90,1.10")
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    if not VAL_CSV.exists() or not TEST_CSV.exists():
        raise SystemExit(f"Missing CSVs: {VAL_CSV} / {TEST_CSV}")
    val = load(VAL_CSV)
    test = load(TEST_CSV)

    taus = [float(t) for t in args.taus.split(",")]

    # Baselines
    val_dilate = aggregate_op(val, "dilate")
    val_close = aggregate_op(val, "close")
    val_perreg = aggregate_op(val, "perreg")
    test_dilate = aggregate_op(test, "dilate")
    test_close = aggregate_op(test, "close")
    test_perreg = aggregate_op(test, "perreg")

    print("=" * 90)
    print(f"BASELINES  alpha={args.alpha:.2f}")
    print("=" * 90)
    for label, agg in [("val_dilate", val_dilate), ("val_close", val_close),
                       ("val_perreg(tau=0.30)", val_perreg),
                       ("test_dilate", test_dilate),
                       ("test_close", test_close),
                       ("test_perreg(tau=0.30)", test_perreg)]:
        print(f"  {label:26s} cont={agg['cont_%']:.2f}%  area={agg['area_%']:.2f}%  "
              f"score={agg['cont_%'] - args.alpha * agg['area_%']:.2f}")

    print("\n" + "=" * 90)
    print("VAL SWEEPS")
    print("=" * 90)

    ps_val = sweep(val, taus, "per_sequence", args.alpha)
    pf_val = sweep(val, taus, "per_frame", args.alpha)

    print("\nPER-SEQUENCE (val):")
    print(ps_val[["tau", "cont_%", "area_%", "score",
                  "n_close_seq"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    # Prefer the shipped tau=0.30 among tied scores (published value).
    top = ps_val[ps_val["score"] >= ps_val["score"].max() - 1e-9]
    if not top.empty and (top["tau"] == 0.30).any():
        ps_best = top[top["tau"] == 0.30].iloc[0]
    else:
        ps_best = ps_val.loc[ps_val["score"].idxmax()]
    print(f"  best tau = {ps_best['tau']}  score={ps_best['score']:.3f}"
          f"  (published tau=0.30 preferred at ties)")

    print("\nPER-FRAME (val):")
    print(pf_val[["tau", "cont_%", "area_%", "score",
                  "n_close_frames"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    pf_best = pf_val.loc[pf_val["score"].idxmax()]
    print(f"  best tau = {pf_best['tau']}  score={pf_best['score']:.3f}")

    # Per-region tau sweep on val (from the pre-computed columns in the CSV).
    perreg_taus_avail = [0.1, 0.2, 0.3, 0.5, 0.7]
    pr_rows = []
    for tv in perreg_taus_avail:
        agg = aggregate_perreg_tau(val, tv)
        if agg is None:
            continue
        agg["score"] = agg["cont_%"] - args.alpha * agg["area_%"]
        pr_rows.append(agg)
    pr_val = pd.DataFrame(pr_rows)
    print("\nPER-REGION (val):")
    if pr_val.empty:
        print("  (no per-region tau columns in val CSV — rerun script 56)")
        pr_best_tau = 0.3
    else:
        print(pr_val[["tau", "cont_%", "area_%", "score"]].to_string(
            index=False, float_format=lambda x: f"{x:.3f}"))
        pr_best_row = pr_val.loc[pr_val["score"].idxmax()]
        pr_best_tau = float(pr_best_row["tau"])
        print(f"  best tau = {pr_best_tau}  score={pr_best_row['score']:.3f}")

    # Apply on test.
    print("\n" + "=" * 90)
    print("TEST APPLICATION  (single tau from val, no re-selection)")
    print("=" * 90)

    tau_ps = float(ps_best["tau"])
    tau_pf = float(pf_best["tau"])
    ps_test = per_sequence_switch(test, tau_ps)
    pf_test = per_frame_switch(test, tau_pf)
    pr_test = aggregate_perreg_tau(test, pr_best_tau)
    if pr_test is None:
        pr_test = aggregate_op(test, "perreg")
        pr_test["tau"] = 0.30

    def score(a):
        return a["cont_%"] - args.alpha * a["area_%"]

    rows = [
        ("always_dilate@35",           test_dilate),
        ("always_close@45",            test_close),
        (f"per_sequence tau={tau_ps}", ps_test),
        (f"per_frame    tau={tau_pf}", pf_test),
        (f"per_region   tau={pr_best_tau}",     pr_test),
    ]
    print(f"\n  {'config':30s} {'cont%':>7s} {'area%':>7s} {'score':>7s}  extra")
    for name, agg in rows:
        extra = ""
        if "n_close_seq" in agg:
            extra = f"n_close_seq={agg['n_close_seq']}/14"
        elif "n_close_frames" in agg:
            extra = (f"n_close_frames={agg['n_close_frames']}/"
                     f"{agg['n_frames']}")
        print(f"  {name:30s} {agg['cont_%']:>7.2f} {agg['area_%']:>7.2f} "
              f"{score(agg):>7.2f}  {extra}")

    # Delta score vs per-sequence.
    delta_pf = score(pf_test) - score(ps_test)
    delta_pr = score(pr_test) - score(ps_test)
    print("\n  vs per-sequence:")
    print(f"    per-frame  delta_score = {delta_pf:+.2f}")
    print(f"    per-region delta_score = {delta_pr:+.2f}")

    # Save.
    out_dir = REPO / "results/07_Neuro"
    ps_val.to_csv(out_dir / "table_locality_val_per_sequence.csv", index=False)
    pf_val.to_csv(out_dir / "table_locality_val_per_frame.csv", index=False)
    summary = pd.DataFrame([
        {"config": n, "cont_%": a["cont_%"], "area_%": a["area_%"],
         "score": score(a),
         "n_close_seq": a.get("n_close_seq"),
         "n_close_frames": a.get("n_close_frames")}
        for n, a in rows
    ])
    summary.to_csv(out_dir / "table_locality_summary_test.csv", index=False)
    print(f"\nSaved -> {out_dir / 'table_locality_val_per_sequence.csv'}")
    print(f"Saved -> {out_dir / 'table_locality_val_per_frame.csv'}")
    print(f"Saved -> {out_dir / 'table_locality_summary_test.csv'}")


if __name__ == "__main__":
    main()
