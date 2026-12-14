#!/usr/bin/env python3
"""
experiments/08_Neuro/53_switched_system.py

Item from review: switched-system end-to-end evaluation.

Rule:
  if parallax_index_px(seq) >= tau_switch:  op = "close"@k_close
  else:                                       op = "dilate"@k_dilate

Threshold tau_switch is swept on val (0000-0006) and the winner is
locked. That single tau is then applied to test (0007-0020) and
compared against:
  - always dilate@k_dilate  (shipped)
  - always close@k_close    (E1 pilot winner on high-parallax subset)

We aggregate containment as micro-average over GT objects, and mean
ROI area as micro-average (weighted by frames) so cross-sequence
comparisons are apples-to-apples.

Inputs:
  results/07_Neuro/parallax_kitti_all.csv    (per-sequence parallax)
  results/04_Ablations/table_close_vs_dilate_perseq_kitti_pilot.csv
    (test set: 0007-0020, close+dilate x kernel grid)
  results/04_Ablations/table_close_vs_dilate_perseq_val7.csv
    (val set: 0000-0006, produced by the parallel E1 run)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PARALLAX_CSV = REPO / "results/07_Neuro/parallax_kitti_all.csv"
TEST_CSV = REPO / "results/04_Ablations/table_close_vs_dilate_perseq_kitti_pilot.csv"
VAL_CSV = REPO / "results/04_Ablations/table_close_vs_dilate_perseq_val7.csv"

TEST_SEQS = [f"{i:04d}" for i in range(7, 21)]
VAL_SEQS = [f"{i:04d}" for i in range(0, 7)]


def load_perseq(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["sequence"] = df["sequence"].astype(str).str.zfill(4)
    return df


def build_switched(perseq: pd.DataFrame, parallax_map: dict,
                   tau_switch: float,
                   k_dilate: int, k_close: int) -> pd.DataFrame:
    """Return per-sequence choice + numbers under the switched rule."""
    rows = []
    for seq, sub in perseq.groupby("sequence"):
        p = parallax_map.get(seq, float("nan"))
        if np.isnan(p):
            continue
        use_close = p >= tau_switch
        op = "close" if use_close else "dilate"
        k = k_close if use_close else k_dilate
        row = sub[(sub["op"] == op) & (sub["kernel"] == k)]
        if row.empty:
            continue
        r = row.iloc[0]
        rows.append({
            "sequence": seq,
            "parallax_index_px": p,
            "chosen_op": op,
            "chosen_kernel": int(k),
            "containment_%": float(r["containment_%"]),
            "mean_roi_area_%": float(r["mean_roi_area_%"]),
            "n_frames": int(r["n_frames"]),
            "n_gt_objects": int(r["n_gt_objects"]),
        })
    return pd.DataFrame(rows)


def aggregate(df: pd.DataFrame) -> dict:
    """Micro-average containment (weighted by GT count) and area (frames)."""
    if df.empty:
        return {"containment_micro_%": float("nan"),
                "mean_roi_area_%": float("nan"),
                "n_seqs": 0, "n_gt_objects": 0, "n_frames": 0}
    tp = float((df["containment_%"] * df["n_gt_objects"] / 100.0).sum())
    ngt = int(df["n_gt_objects"].sum())
    area = float((df["mean_roi_area_%"] * df["n_frames"]).sum()
                 / max(1, df["n_frames"].sum()))
    return {
        "containment_micro_%": (tp / ngt * 100.0) if ngt else float("nan"),
        "mean_roi_area_%": area,
        "n_seqs": int(len(df)),
        "n_gt_objects": ngt,
        "n_frames": int(df["n_frames"].sum()),
    }


def build_baseline(perseq: pd.DataFrame, op: str, k: int) -> pd.DataFrame:
    sub = perseq[(perseq["op"] == op) & (perseq["kernel"] == k)].copy()
    sub["chosen_op"] = op
    sub["chosen_kernel"] = int(k)
    return sub[["sequence", "containment_%", "mean_roi_area_%",
                "n_frames", "n_gt_objects", "chosen_op", "chosen_kernel"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-dilate", type=int, default=35)
    ap.add_argument("--k-close", type=int, default=45)
    ap.add_argument("--taus", type=str,
                    default="0.10,0.20,0.30,0.40,0.50,0.70,0.90,1.00,1.10,1.20")
    args = ap.parse_args()

    if not PARALLAX_CSV.exists():
        raise SystemExit(f"Missing {PARALLAX_CSV} — run 44_parallax_index.py --kitti-all")
    if not VAL_CSV.exists():
        raise SystemExit(f"Missing {VAL_CSV} — expected val perseq output")
    if not TEST_CSV.exists():
        raise SystemExit(f"Missing {TEST_CSV}")

    parallax = pd.read_csv(PARALLAX_CSV, comment="#")
    parallax["sequence"] = parallax["sequence"].astype(str).str.zfill(4)
    par_map = dict(zip(parallax["sequence"], parallax["parallax_index_px"]))

    test = load_perseq(TEST_CSV)
    val = load_perseq(VAL_CSV)

    print("=" * 88)
    print(f"Switched system: k_dilate={args.k_dilate}  k_close={args.k_close}")
    print("=" * 88)
    print(f"Val sequences ({len(VAL_SEQS)}):  {VAL_SEQS}")
    print(f"Test sequences ({len(TEST_SEQS)}): {TEST_SEQS}")

    print("\nParallax index per sequence:")
    for seq in VAL_SEQS + TEST_SEQS:
        p = par_map.get(seq, float("nan"))
        which = "val " if seq in VAL_SEQS else "test"
        print(f"  {which} {seq}: {p:.3f} px")

    taus = [float(t) for t in args.taus.split(",")]

    val_rows = []
    for tau in taus:
        sw = build_switched(val, par_map, tau, args.k_dilate, args.k_close)
        agg = aggregate(sw)
        n_close = int((sw["chosen_op"] == "close").sum())
        n_dilate = int((sw["chosen_op"] == "dilate").sum())
        val_rows.append({
            "tau_switch": tau,
            "n_close_val": n_close,
            "n_dilate_val": n_dilate,
            **agg,
        })
    val_df = pd.DataFrame(val_rows)

    # Baselines on val.
    val_dilate = aggregate(build_baseline(val, "dilate", args.k_dilate))
    val_close  = aggregate(build_baseline(val, "close",  args.k_close))

    print("\n" + "=" * 88)
    print(f"VAL SWEEP (0000-0006, {val_dilate['n_gt_objects']} GT objects)")
    print("=" * 88)
    print(val_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n  always dilate@{args.k_dilate}  cont={val_dilate['containment_micro_%']:.2f}%  "
          f"area={val_dilate['mean_roi_area_%']:.2f}%")
    print(f"  always close@{args.k_close}  cont={val_close['containment_micro_%']:.2f}%  "
          f"area={val_close['mean_roi_area_%']:.2f}%")

    # Choose the tau that maximises containment_micro_% - alpha * area on val.
    # Default alpha=1 (equal weight) is a simple starting point; report all.
    def score(row, alpha):
        return row["containment_micro_%"] - alpha * row["mean_roi_area_%"]

    print("\n  Val selection (score = containment - alpha * area):")
    for alpha in [0.5, 1.0, 2.0]:
        idx = val_df.apply(lambda r: score(r, alpha), axis=1).idxmax()
        best = val_df.iloc[idx]
        print(f"    alpha={alpha:.1f}: best tau={best['tau_switch']:.2f}  "
              f"cont={best['containment_micro_%']:.2f}%  "
              f"area={best['mean_roi_area_%']:.2f}%")

    # Pick tau at alpha=1 as headline (default trade-off).
    idx_pick = val_df.apply(lambda r: score(r, 1.0), axis=1).idxmax()
    tau_pick = float(val_df.iloc[idx_pick]["tau_switch"])

    # Also try selecting tau by "keep containment >= always-dilate - 3 pp,
    # then minimise area" which is a more paper-friendly selection rule.
    dilate_val_cont = val_dilate["containment_micro_%"]
    admissible = val_df[val_df["containment_micro_%"]
                        >= dilate_val_cont - 3.0]
    if not admissible.empty:
        tau_paper = float(
            admissible.loc[admissible["mean_roi_area_%"].idxmin(),
                           "tau_switch"])
    else:
        tau_paper = tau_pick

    print(f"\n  Val-selected tau (alpha=1):                   tau = {tau_pick:.2f}")
    print(f"  Val-selected tau (cont>=dilate-3pp, min area): tau = {tau_paper:.2f}")

    # Apply both to test.
    print("\n" + "=" * 88)
    print(f"TEST APPLICATION (0007-0020, one shot, no re-selection)")
    print("=" * 88)
    test_dilate = aggregate(build_baseline(test, "dilate", args.k_dilate))
    test_close  = aggregate(build_baseline(test, "close",  args.k_close))

    for label, tau in [(f"switched(alpha=1) tau={tau_pick}", tau_pick),
                       (f"switched(paper) tau={tau_paper}", tau_paper)]:
        sw_test = build_switched(test, par_map, tau,
                                 args.k_dilate, args.k_close)
        agg_t = aggregate(sw_test)
        n_close = int((sw_test["chosen_op"] == "close").sum())
        n_dilate = int((sw_test["chosen_op"] == "dilate").sum())
        print(f"\n  {label}  "
              f"[n_close={n_close}, n_dilate={n_dilate}]")
        print(f"    cont_micro = {agg_t['containment_micro_%']:.2f}%  "
              f"area = {agg_t['mean_roi_area_%']:.2f}%")
        print("    per-sequence choice:")
        for _, r in sw_test.sort_values("parallax_index_px",
                                        ascending=False).iterrows():
            print(f"      {r['sequence']}  parallax={r['parallax_index_px']:.3f}  "
                  f"-> {r['chosen_op']}@{r['chosen_kernel']}  "
                  f"cont={r['containment_%']:.2f}  "
                  f"area={r['mean_roi_area_%']:.2f}")

    print("\n" + "-" * 88)
    print("BASELINES ON TEST:")
    print(f"  always dilate@{args.k_dilate}   cont={test_dilate['containment_micro_%']:.2f}%  "
          f"area={test_dilate['mean_roi_area_%']:.2f}%")
    print(f"  always close@{args.k_close}   cont={test_close['containment_micro_%']:.2f}%  "
          f"area={test_close['mean_roi_area_%']:.2f}%")

    # Save all results.
    out_dir = REPO / "results/07_Neuro"
    val_df.to_csv(out_dir / "table_switched_val_sweep.csv", index=False)
    # Save the final per-sequence application.
    final_rows = []
    for tag, tau in [("switched_alpha1", tau_pick),
                     ("switched_paper", tau_paper)]:
        sw_test = build_switched(test, par_map, tau,
                                 args.k_dilate, args.k_close)
        sw_test["tag"] = tag
        sw_test["tau_switch"] = tau
        final_rows.append(sw_test)
        # Include val too for reference.
        sw_val = build_switched(val, par_map, tau,
                                args.k_dilate, args.k_close)
        sw_val["tag"] = tag + "_val"
        sw_val["tau_switch"] = tau
        final_rows.append(sw_val)
    pd.concat(final_rows, ignore_index=True).to_csv(
        out_dir / "table_switched_test_perseq.csv", index=False)

    # Aggregate summary for the paper.
    summary_rows = []
    for name, agg in [
        ("val_dilate@%d" % args.k_dilate,  val_dilate),
        ("val_close@%d" % args.k_close,   val_close),
        (f"val_switched_paper_tau{tau_paper}",
         aggregate(build_switched(val, par_map, tau_paper,
                                  args.k_dilate, args.k_close))),
        ("test_dilate@%d" % args.k_dilate, test_dilate),
        ("test_close@%d" % args.k_close,  test_close),
        (f"test_switched_alpha1_tau{tau_pick}",
         aggregate(build_switched(test, par_map, tau_pick,
                                  args.k_dilate, args.k_close))),
        (f"test_switched_paper_tau{tau_paper}",
         aggregate(build_switched(test, par_map, tau_paper,
                                  args.k_dilate, args.k_close))),
    ]:
        summary_rows.append({"config": name, **agg})
    pd.DataFrame(summary_rows).to_csv(
        out_dir / "table_switched_summary.csv", index=False)

    print(f"\nSaved -> {out_dir / 'table_switched_val_sweep.csv'}")
    print(f"Saved -> {out_dir / 'table_switched_test_perseq.csv'}")
    print(f"Saved -> {out_dir / 'table_switched_summary.csv'}")


if __name__ == "__main__":
    main()
