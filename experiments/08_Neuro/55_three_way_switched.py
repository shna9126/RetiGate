#!/usr/bin/env python3
"""
experiments/08_Neuro/55_three_way_switched.py

Three-way switched system:
  parallax < tau_low             -> contrast-gain (E4 config, fixed)
  tau_low <= parallax < tau_high -> dilate@k_dilate    (shipped)
  parallax >= tau_high           -> close@k_close      (E1 winner)

Both thresholds selected on val (0000-0006). One E4 config used globally,
selected on val too. Then applied one-shot to test (0007-0020) and
compared to always-dilate, always-close, and the two-way switched
system from script 53.

Inputs:
  results/07_Neuro/parallax_kitti_all.csv
  results/04_Ablations/table_close_vs_dilate_perseq_kitti_pilot.csv
    (test 0007-0020, dilate/close x kernels)
  results/04_Ablations/table_close_vs_dilate_perseq_val7.csv
    (val 0000-0006, dilate/close x kernels)
  results/04_Ablations/table_local_contrast_gain_perseq_<val|test>.csv
    (per-sequence E4 tables, produced by 45_local_contrast_gain.py)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PARALLAX_CSV = REPO / "results/07_Neuro/parallax_kitti_all.csv"

TEST_E1_CSV = REPO / "results/04_Ablations/table_close_vs_dilate_perseq_kitti_pilot.csv"
VAL_E1_CSV = REPO / "results/04_Ablations/table_close_vs_dilate_perseq_val7.csv"

# The E4 script writes to <_kitti_pilot> using the current --dataset. We
# will move the val/test outputs to explicit names, matching the E1 pattern.
TEST_E4_CSV = REPO / "results/04_Ablations/table_local_contrast_gain_perseq_test14.csv"
VAL_E4_CSV = REPO / "results/04_Ablations/table_local_contrast_gain_perseq_val7.csv"

TEST_SEQS = [f"{i:04d}" for i in range(7, 21)]
VAL_SEQS = [f"{i:04d}" for i in range(0, 7)]


def load_e1(path):
    df = pd.read_csv(path)
    df["sequence"] = df["sequence"].astype(str).str.zfill(4)
    return df


def load_e4(path):
    df = pd.read_csv(path)
    df["sequence"] = df["sequence"].astype(str).str.zfill(4)
    return df


def aggregate(df):
    if df.empty:
        return {"cont_%": float("nan"), "area_%": float("nan"),
                "n_seqs": 0, "n_gt": 0, "n_frames": 0}
    tp = float((df["containment_%"] * df["n_gt_objects"] / 100.0).sum())
    ngt = int(df["n_gt_objects"].sum())
    area = float((df["mean_roi_area_%"] * df["n_frames"]).sum()
                 / max(1, df["n_frames"].sum()))
    return {"cont_%": (tp / ngt * 100.0) if ngt else float("nan"),
            "area_%": area, "n_seqs": int(len(df)),
            "n_gt": ngt,
            "n_frames": int(df["n_frames"].sum())}


def build_three_way(e1_df, e4_df, par_map, tau_low, tau_high,
                    e4_config: str, k_dilate: int, k_close: int):
    rows = []
    for seq in sorted(set(e1_df["sequence"].unique())):
        p = par_map.get(seq, float("nan"))
        if np.isnan(p):
            continue
        if p < tau_low:
            op = "e4"
            source = e4_df[(e4_df["sequence"] == seq)
                           & (e4_df["config"] == e4_config)]
            if source.empty:
                # Fallback to dilate if E4 config missing for this seq.
                op = "dilate"
                source = e1_df[(e1_df["sequence"] == seq)
                               & (e1_df["op"] == "dilate")
                               & (e1_df["kernel"] == k_dilate)]
            chosen_k = 0 if op == "e4" else k_dilate
        elif p < tau_high:
            op = "dilate"
            source = e1_df[(e1_df["sequence"] == seq)
                           & (e1_df["op"] == "dilate")
                           & (e1_df["kernel"] == k_dilate)]
            chosen_k = k_dilate
        else:
            op = "close"
            source = e1_df[(e1_df["sequence"] == seq)
                           & (e1_df["op"] == "close")
                           & (e1_df["kernel"] == k_close)]
            chosen_k = k_close
        if source.empty:
            continue
        r = source.iloc[0]
        rows.append({
            "sequence": seq, "parallax_index_px": p,
            "chosen_op": op, "chosen_kernel": chosen_k,
            "e4_config": e4_config if op == "e4" else "",
            "containment_%": float(r["containment_%"]),
            "mean_roi_area_%": float(r["mean_roi_area_%"]),
            "n_frames": int(r["n_frames"]),
            "n_gt_objects": int(r["n_gt_objects"]),
        })
    return pd.DataFrame(rows)


def two_way_switched(e1_df, par_map, tau, k_dilate, k_close):
    rows = []
    for seq in sorted(set(e1_df["sequence"].unique())):
        p = par_map.get(seq, float("nan"))
        if np.isnan(p):
            continue
        op = "close" if p >= tau else "dilate"
        k = k_close if op == "close" else k_dilate
        r = e1_df[(e1_df["sequence"] == seq)
                  & (e1_df["op"] == op)
                  & (e1_df["kernel"] == k)]
        if r.empty:
            continue
        r0 = r.iloc[0]
        rows.append({
            "sequence": seq, "parallax_index_px": p,
            "chosen_op": op, "chosen_kernel": k,
            "containment_%": float(r0["containment_%"]),
            "mean_roi_area_%": float(r0["mean_roi_area_%"]),
            "n_frames": int(r0["n_frames"]),
            "n_gt_objects": int(r0["n_gt_objects"]),
        })
    return pd.DataFrame(rows)


def baseline_only(e1_df, op, k):
    r = e1_df[(e1_df["op"] == op) & (e1_df["kernel"] == k)].copy()
    r["chosen_op"] = op
    r["chosen_kernel"] = k
    return r[["sequence", "containment_%", "mean_roi_area_%",
              "n_frames", "n_gt_objects", "chosen_op", "chosen_kernel"]]


def val_pick_e4_config(e4_df_val, par_map, k_dilate: int = 35,
                       cutoff: float = 0.40):
    """Return the E4 config that beats always-dilate@k_dilate on low-parallax
    val sequences by highest (containment - area) margin."""
    low_seqs = [s for s in VAL_SEQS if par_map.get(s, 99.0) < cutoff]
    if not low_seqs:
        return None, None
    print(f"    E4 selection uses val low-parallax seqs (<{cutoff}px): {low_seqs}")
    best_score = -1e9
    best_cfg = None
    stats = []
    for cfg, sub in e4_df_val[e4_df_val["config"] != "baseline_shipped_dilate35"
                              ].groupby("config"):
        s = sub[sub["sequence"].isin(low_seqs)]
        if s.empty:
            continue
        agg = aggregate(s)
        score = agg["cont_%"] - agg["area_%"]
        stats.append({"config": cfg, "cont_%": agg["cont_%"],
                      "area_%": agg["area_%"], "score": score})
        if score > best_score:
            best_score = score
            best_cfg = cfg
    if stats:
        st = pd.DataFrame(stats).sort_values("score", ascending=False)
        print("    E4 config scores on low-parallax val (cont - area):")
        print(st.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    return best_cfg, best_score


def sweep_three_way(e1_df, e4_df, par_map, e4_config,
                    tau_lows, tau_highs, k_dilate, k_close, alpha=1.0):
    rows = []
    for tl in tau_lows:
        for th in tau_highs:
            if th < tl:
                continue
            sw = build_three_way(e1_df, e4_df, par_map, tl, th,
                                 e4_config, k_dilate, k_close)
            agg = aggregate(sw)
            n_e4 = int((sw["chosen_op"] == "e4").sum())
            n_dilate = int((sw["chosen_op"] == "dilate").sum())
            n_close = int((sw["chosen_op"] == "close").sum())
            rows.append({
                "tau_low": tl, "tau_high": th,
                "n_e4": n_e4, "n_dilate": n_dilate, "n_close": n_close,
                "cont_%": agg["cont_%"], "area_%": agg["area_%"],
                "score": agg["cont_%"] - alpha * agg["area_%"],
                "n_seqs": agg["n_seqs"], "n_gt": agg["n_gt"],
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-dilate", type=int, default=35)
    ap.add_argument("--k-close", type=int, default=45)
    ap.add_argument("--tau-lows", type=str,
                    default="0.05,0.10,0.20,0.30,0.40,0.50,0.60")
    ap.add_argument("--tau-highs", type=str,
                    default="0.20,0.30,0.40,0.50,0.70,0.90,1.10")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--e4-config", type=str, default="",
                    help="If empty, pick from val low-parallax sequences.")
    ap.add_argument("--e4-low-parallax-cutoff", type=float, default=0.40)
    args = ap.parse_args()

    for path in [PARALLAX_CSV, TEST_E1_CSV, VAL_E1_CSV, TEST_E4_CSV, VAL_E4_CSV]:
        if not path.exists():
            raise SystemExit(f"Missing: {path}")

    parallax = pd.read_csv(PARALLAX_CSV, comment="#")
    parallax["sequence"] = parallax["sequence"].astype(str).str.zfill(4)
    par_map = dict(zip(parallax["sequence"],
                       parallax["parallax_index_px"]))

    e1_val = load_e1(VAL_E1_CSV)
    e1_test = load_e1(TEST_E1_CSV)
    e4_val = load_e4(VAL_E4_CSV)
    e4_test = load_e4(TEST_E4_CSV)

    print("=" * 90)
    print("THREE-WAY SWITCHED SYSTEM  (E4 | dilate@%d | close@%d)"
          % (args.k_dilate, args.k_close))
    print("=" * 90)

    # ── Pick E4 config on val ─────────────────────────────────
    if not args.e4_config:
        print("\nSelecting E4 config on val low-parallax sequences:")
        e4_cfg, _ = val_pick_e4_config(
            e4_val, par_map, cutoff=args.e4_low_parallax_cutoff)
        if e4_cfg is None:
            raise SystemExit("No E4 config picked — no low-parallax val seqs?")
    else:
        e4_cfg = args.e4_config
    print(f"\nE4 config selected: {e4_cfg}")

    # ── Sweep thresholds on val ───────────────────────────────
    tau_lows = [float(x) for x in args.tau_lows.split(",")]
    tau_highs = [float(x) for x in args.tau_highs.split(",")]

    val_sweep = sweep_three_way(
        e1_val, e4_val, par_map, e4_cfg,
        tau_lows, tau_highs,
        args.k_dilate, args.k_close, alpha=args.alpha)

    # Baselines on val + test.
    val_dilate = aggregate(baseline_only(e1_val, "dilate", args.k_dilate))
    val_close = aggregate(baseline_only(e1_val, "close", args.k_close))
    test_dilate = aggregate(baseline_only(e1_test, "dilate", args.k_dilate))
    test_close = aggregate(baseline_only(e1_test, "close", args.k_close))

    print("\n" + "=" * 90)
    print("VAL SWEEP  (alpha=%.2f, k_dilate=%d, k_close=%d, E4=%s)"
          % (args.alpha, args.k_dilate, args.k_close, e4_cfg))
    print("=" * 90)
    print(f"  always dilate@{args.k_dilate}:  cont={val_dilate['cont_%']:.2f}%  area={val_dilate['area_%']:.2f}%")
    print(f"  always close@{args.k_close}:   cont={val_close['cont_%']:.2f}%  area={val_close['area_%']:.2f}%")
    two_way_val = two_way_switched(e1_val, par_map, 0.30,
                                   args.k_dilate, args.k_close)
    two_way_val_agg = aggregate(two_way_val)
    print(f"  two-way(tau=0.30):   cont={two_way_val_agg['cont_%']:.2f}%  area={two_way_val_agg['area_%']:.2f}%")

    top = val_sweep.sort_values("score", ascending=False).head(15)
    print("\n  Top 15 (tau_low, tau_high) by score = cont - alpha*area:")
    print(top.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    best_row = val_sweep.loc[val_sweep["score"].idxmax()]
    tl_pick = float(best_row["tau_low"])
    th_pick = float(best_row["tau_high"])
    print(f"\n  VAL PICK: tau_low={tl_pick:.2f}  tau_high={th_pick:.2f}  "
          f"(cont={best_row['cont_%']:.2f}%  area={best_row['area_%']:.2f}%)")

    # ── Apply on test ────────────────────────────────────────
    print("\n" + "=" * 90)
    print("TEST APPLICATION  (one shot with val-picked thresholds)")
    print("=" * 90)
    three_way_test = build_three_way(e1_test, e4_test, par_map,
                                     tl_pick, th_pick, e4_cfg,
                                     args.k_dilate, args.k_close)
    three_way_agg = aggregate(three_way_test)
    two_way_test = two_way_switched(e1_test, par_map, 0.30,
                                    args.k_dilate, args.k_close)
    two_way_test_agg = aggregate(two_way_test)

    print(f"  always dilate@{args.k_dilate}:  cont={test_dilate['cont_%']:.2f}%  area={test_dilate['area_%']:.2f}%")
    print(f"  always close@{args.k_close}:   cont={test_close['cont_%']:.2f}%  area={test_close['area_%']:.2f}%")
    print(f"  two-way(tau=0.30):   cont={two_way_test_agg['cont_%']:.2f}%  area={two_way_test_agg['area_%']:.2f}%")
    print(f"  THREE-WAY(tl={tl_pick:.2f}, th={th_pick:.2f}): "
          f"cont={three_way_agg['cont_%']:.2f}%  area={three_way_agg['area_%']:.2f}%")

    n_e4 = int((three_way_test["chosen_op"] == "e4").sum())
    n_di = int((three_way_test["chosen_op"] == "dilate").sum())
    n_cl = int((three_way_test["chosen_op"] == "close").sum())
    print(f"    -> n_e4={n_e4}  n_dilate={n_di}  n_close={n_cl}")

    print("\n  Per-sequence choices on test:")
    for _, r in three_way_test.sort_values(
            "parallax_index_px", ascending=False).iterrows():
        tag = f"@{r['chosen_kernel']}" if r["chosen_op"] != "e4" else f" ({e4_cfg})"
        print(f"    {r['sequence']}  parallax={r['parallax_index_px']:.3f}  "
              f"-> {r['chosen_op']}{tag}  "
              f"cont={r['containment_%']:.2f}  area={r['mean_roi_area_%']:.2f}")

    # ── Score summary ────────────────────────────────────────
    def score(cont, area, a=1.0):
        return cont - a * area

    delta_two = (score(three_way_agg["cont_%"], three_way_agg["area_%"])
                 - score(two_way_test_agg["cont_%"], two_way_test_agg["area_%"]))
    delta_dilate = (score(three_way_agg["cont_%"], three_way_agg["area_%"])
                    - score(test_dilate["cont_%"], test_dilate["area_%"]))

    print("\n" + "-" * 90)
    print(f"HEADLINE (alpha=1.0)")
    print(f"  three-way score = {score(three_way_agg['cont_%'], three_way_agg['area_%']):.2f}")
    print(f"  two-way    score = {score(two_way_test_agg['cont_%'], two_way_test_agg['area_%']):.2f}")
    print(f"  always-dilate    = {score(test_dilate['cont_%'], test_dilate['area_%']):.2f}")
    print(f"  three-way vs two-way : Δscore = {delta_two:+.2f}")
    print(f"  three-way vs dilate  : Δscore = {delta_dilate:+.2f}")

    # ── Save ─────────────────────────────────────────────────
    out_dir = REPO / "results/07_Neuro"
    val_sweep.to_csv(out_dir / "table_three_way_val_sweep.csv", index=False)
    three_way_test.to_csv(out_dir / "table_three_way_test_perseq.csv", index=False)
    summary_rows = [
        {"config": f"always_dilate@{args.k_dilate}", **test_dilate},
        {"config": f"always_close@{args.k_close}", **test_close},
        {"config": f"two_way_tau0.30", **two_way_test_agg},
        {"config": f"three_way_tl{tl_pick}_th{th_pick}_{e4_cfg}",
         **three_way_agg},
    ]
    pd.DataFrame(summary_rows).to_csv(
        out_dir / "table_three_way_summary.csv", index=False)
    print(f"\nSaved -> {out_dir / 'table_three_way_val_sweep.csv'}")
    print(f"Saved -> {out_dir / 'table_three_way_test_perseq.csv'}")
    print(f"Saved -> {out_dir / 'table_three_way_summary.csv'}")


if __name__ == "__main__":
    main()
