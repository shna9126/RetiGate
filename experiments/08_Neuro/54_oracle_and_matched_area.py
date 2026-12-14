#!/usr/bin/env python3
"""
experiments/08_Neuro/54_oracle_and_matched_area.py

Final two comparisons the review requested:

(a) Oracle-vs-switched: for each of {dilate@35, close@45}, per-sequence
    pick the option that maximises score = containment - alpha*area.
    Aggregate. Compare
      baseline (always-dilate@35)
        -> switched (tau=0.30 selected on val, item 5)
          -> oracle (best-per-seq using ground truth in hindsight)
    Report the fraction of the switching improvement the tau=0.30 policy
    actually recovers: (switched - baseline) / (oracle - baseline).

(b) Best-fixed-at-matched-area: at the switched system's aggregate
    area (~71.83%), what containment does the best single fixed
    operation (dilate@k or close@k) achieve? This is the "sweep the
    kernel to match" comparison the reviewer will make in their head.

Assumes the test perseq table (dilate,close x {25,35,45,55,75}) is
present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TEST_CSV = REPO / "results/04_Ablations/table_close_vs_dilate_perseq_kitti_pilot.csv"
PARALLAX_CSV = REPO / "results/07_Neuro/parallax_kitti_all.csv"

TAU_SWITCH = 0.30
K_DILATE = 35
K_CLOSE = 45


def aggregate(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"cont_%": float("nan"), "area_%": float("nan"),
                "n_seqs": 0, "n_gt": 0, "n_frames": 0}
    tp = float((df["containment_%"] * df["n_gt_objects"] / 100.0).sum())
    ngt = int(df["n_gt_objects"].sum())
    area = float((df["mean_roi_area_%"] * df["n_frames"]).sum()
                 / max(1, df["n_frames"].sum()))
    return {"cont_%": (tp / ngt * 100.0) if ngt else float("nan"),
            "area_%": area,
            "n_seqs": int(len(df)),
            "n_gt": ngt,
            "n_frames": int(df["n_frames"].sum())}


def build_switched(perseq, par_map, tau):
    rows = []
    for seq, sub in perseq.groupby("sequence"):
        p = par_map.get(seq, float("nan"))
        if np.isnan(p):
            continue
        op = "close" if p >= tau else "dilate"
        k = K_CLOSE if op == "close" else K_DILATE
        row = sub[(sub["op"] == op) & (sub["kernel"] == k)]
        if row.empty:
            continue
        r = row.iloc[0]
        rows.append({"sequence": seq, "chosen_op": op, "chosen_kernel": k,
                     "containment_%": float(r["containment_%"]),
                     "mean_roi_area_%": float(r["mean_roi_area_%"]),
                     "n_frames": int(r["n_frames"]),
                     "n_gt_objects": int(r["n_gt_objects"])})
    return pd.DataFrame(rows)


def build_oracle(perseq, alpha: float):
    """Per-seq pick between (dilate@K_DILATE, close@K_CLOSE) to maximise
    score = cont - alpha * area."""
    rows = []
    for seq, sub in perseq.groupby("sequence"):
        d = sub[(sub["op"] == "dilate") & (sub["kernel"] == K_DILATE)]
        c = sub[(sub["op"] == "close") & (sub["kernel"] == K_CLOSE)]
        if d.empty or c.empty:
            continue
        dr, cr = d.iloc[0], c.iloc[0]
        d_score = dr["containment_%"] - alpha * dr["mean_roi_area_%"]
        c_score = cr["containment_%"] - alpha * cr["mean_roi_area_%"]
        pick = cr if c_score >= d_score else dr
        chosen_op = "close" if c_score >= d_score else "dilate"
        chosen_k = K_CLOSE if chosen_op == "close" else K_DILATE
        rows.append({"sequence": seq, "chosen_op": chosen_op,
                     "chosen_kernel": chosen_k,
                     "containment_%": float(pick["containment_%"]),
                     "mean_roi_area_%": float(pick["mean_roi_area_%"]),
                     "n_frames": int(pick["n_frames"]),
                     "n_gt_objects": int(pick["n_gt_objects"])})
    return pd.DataFrame(rows)


def matched_area_search(perseq, target_area: float):
    """For each fixed (op, k), aggregate on test. Return sorted table."""
    rows = []
    for (op, k), sub in perseq.groupby(["op", "kernel"]):
        agg = aggregate(sub)
        rows.append({
            "config": f"{op}@{k}", "op": op, "kernel": int(k),
            "cont_%": agg["cont_%"], "area_%": agg["area_%"],
            "abs_delta_area": abs(agg["area_%"] - target_area),
        })
    return pd.DataFrame(rows).sort_values("abs_delta_area")


def interp_containment_at_area(rows, target_area: float, op: str):
    """Linear interpolation of containment(area) for a fixed op family."""
    d = pd.DataFrame(rows)
    d = d[d["op"] == op].sort_values("area_%")
    xs = d["area_%"].to_numpy()
    ys = d["cont_%"].to_numpy()
    if target_area <= xs.min() or target_area >= xs.max():
        return float("nan")
    return float(np.interp(target_area, xs, ys))


def main():
    perseq = pd.read_csv(TEST_CSV)
    perseq["sequence"] = perseq["sequence"].astype(str).str.zfill(4)
    parallax = pd.read_csv(PARALLAX_CSV, comment="#")
    parallax["sequence"] = parallax["sequence"].astype(str).str.zfill(4)
    par_map = dict(zip(parallax["sequence"], parallax["parallax_index_px"]))

    # Baselines (always dilate@K_DILATE, always close@K_CLOSE).
    dilate_df = perseq[(perseq["op"] == "dilate")
                       & (perseq["kernel"] == K_DILATE)]
    close_df = perseq[(perseq["op"] == "close")
                      & (perseq["kernel"] == K_CLOSE)]
    dilate_agg = aggregate(dilate_df)
    close_agg = aggregate(close_df)

    # Switched policy (tau=0.30).
    sw_df = build_switched(perseq, par_map, TAU_SWITCH)
    sw_agg = aggregate(sw_df)

    print("=" * 90)
    print(f"BASELINES on test (dilate@{K_DILATE}, close@{K_CLOSE})")
    print("=" * 90)
    print(f"  always dilate@{K_DILATE}: cont={dilate_agg['cont_%']:.2f}%  area={dilate_agg['area_%']:.2f}%")
    print(f"  always close@{K_CLOSE}:  cont={close_agg['cont_%']:.2f}%  area={close_agg['area_%']:.2f}%")
    print(f"  switched(tau={TAU_SWITCH}):    cont={sw_agg['cont_%']:.2f}%  area={sw_agg['area_%']:.2f}%")

    # ── ORACLE ────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("(a) ORACLE COMPARISON  per-seq pick of {dilate@%d, close@%d}"
          % (K_DILATE, K_CLOSE))
    print("=" * 90)

    oracle_summary_rows = []
    for alpha in [0.25, 0.5, 1.0, 2.0]:
        oracle_df = build_oracle(perseq, alpha)
        ora_agg = aggregate(oracle_df)

        base_score = dilate_agg["cont_%"] - alpha * dilate_agg["area_%"]
        sw_score = sw_agg["cont_%"] - alpha * sw_agg["area_%"]
        ora_score = ora_agg["cont_%"] - alpha * ora_agg["area_%"]

        if abs(ora_score - base_score) > 1e-9:
            recovered = ((sw_score - base_score)
                         / (ora_score - base_score) * 100.0)
        else:
            recovered = float("nan")

        n_close_ora = int((oracle_df["chosen_op"] == "close").sum())
        n_close_sw = int((sw_df["chosen_op"] == "close").sum())
        agreement = sum(
            1 for _, r in oracle_df.iterrows()
            if r["chosen_op"] == sw_df[sw_df["sequence"] == r["sequence"]
                                       ].iloc[0]["chosen_op"]
        )
        print(f"\n  alpha={alpha:.2f}:")
        print(f"    baseline(dilate)  cont={dilate_agg['cont_%']:.2f}%  "
              f"area={dilate_agg['area_%']:.2f}%  "
              f"score={base_score:.2f}")
        print(f"    switched(tau0.30) cont={sw_agg['cont_%']:.2f}%  "
              f"area={sw_agg['area_%']:.2f}%  "
              f"score={sw_score:.2f}")
        print(f"    oracle            cont={ora_agg['cont_%']:.2f}%  "
              f"area={ora_agg['area_%']:.2f}%  "
              f"score={ora_score:.2f}  "
              f"(n_close={n_close_ora}/14)")
        print(f"    switched picks agree with oracle on {agreement}/14 seqs")
        print(f"    RECOVERED = {recovered:.1f}%  "
              f"of the oracle improvement over baseline")

        oracle_summary_rows.append({
            "alpha": alpha,
            "baseline_cont_%": dilate_agg["cont_%"],
            "baseline_area_%": dilate_agg["area_%"],
            "switched_cont_%": sw_agg["cont_%"],
            "switched_area_%": sw_agg["area_%"],
            "oracle_cont_%": ora_agg["cont_%"],
            "oracle_area_%": ora_agg["area_%"],
            "recovered_pct": recovered,
            "n_close_oracle": n_close_ora,
            "n_close_switched": n_close_sw,
            "agreement": agreement,
        })

    # ── MATCHED AREA ──────────────────────────────────────────
    print("\n" + "=" * 90)
    print(f"(b) BEST-FIXED-AT-MATCHED-AREA  target = switched area = "
          f"{sw_agg['area_%']:.2f}%")
    print("=" * 90)
    ma = matched_area_search(perseq, sw_agg["area_%"])
    print("\n  All fixed configs, sorted by |area - target|:")
    print(ma.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n  Nearest fixed operation (single-config comparison):")
    best_row = ma.iloc[0]
    delta_cont = sw_agg["cont_%"] - best_row["cont_%"]
    print(f"    nearest = {best_row['config']:15s} at area="
          f"{best_row['area_%']:.2f}%  cont={best_row['cont_%']:.2f}%")
    print(f"    switched cont at same-ish area = {sw_agg['cont_%']:.2f}%  "
          f"(delta = +{delta_cont:.2f} pp)")

    # Interpolated matched-area (fair comparison — no config exactly at
    # 71.83 area, so linearly interpolate on each family).
    interp_rows = []
    for op in ("dilate", "close"):
        cy = interp_containment_at_area(
            ma[["cont_%", "area_%", "op"]].to_dict("records"),
            sw_agg["area_%"], op)
        interp_rows.append({"op": op, "target_area_%": sw_agg["area_%"],
                            "interp_cont_%": cy})
    interp_df = pd.DataFrame(interp_rows)
    print("\n  Linearly interpolated containment at target area within each op:")
    print(interp_df.to_string(index=False,
                              float_format=lambda x: f"{x:.2f}"))

    best_interp = interp_df.dropna(subset=["interp_cont_%"])
    if not best_interp.empty:
        bi = best_interp.loc[best_interp["interp_cont_%"].idxmax()]
        delta_interp = sw_agg["cont_%"] - float(bi["interp_cont_%"])
        print(f"\n  BEST FIXED interpolated at area={sw_agg['area_%']:.2f}%: "
              f"{bi['op']}@?  cont={bi['interp_cont_%']:.2f}%")
        print(f"  switched cont advantage over best-fixed-at-matched-area = "
              f"+{delta_interp:.2f} pp")

    # ── SAVE ──────────────────────────────────────────────────
    out_dir = REPO / "results/07_Neuro"
    pd.DataFrame(oracle_summary_rows).to_csv(
        out_dir / "table_oracle_vs_switched.csv", index=False)
    ma.to_csv(out_dir / "table_matched_area_search.csv", index=False)
    interp_df.to_csv(
        out_dir / "table_matched_area_interpolated.csv", index=False)

    print("\n" + "-" * 90)
    print("Saved -> results/07_Neuro/table_oracle_vs_switched.csv")
    print("Saved -> results/07_Neuro/table_matched_area_search.csv")
    print("Saved -> results/07_Neuro/table_matched_area_interpolated.csv")


if __name__ == "__main__":
    main()
