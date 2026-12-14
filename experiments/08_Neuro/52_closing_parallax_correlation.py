#!/usr/bin/env python3
"""
experiments/08_Neuro/52_closing_parallax_correlation.py

Item 2 of the review follow-up: does closing's Pareto benefit correlate
with the parallax index?

Merges:
  results/07_Neuro/parallax_kitti.csv                      (14 sequences)
  results/04_Ablations/table_close_vs_dilate_perseq_kitti_pilot.csv
    (dilate + close at k in {25,35,45,55,75}, per sequence)

For each sequence and each closing kernel k:
  d_area_pp = area(shipped dilate@35) - area(close@k)
  d_cont_pp = containment(shipped dilate@35) - containment(close@k)

Then Pearson + Spearman correlation of (d_area_pp, parallax_index_px)
and (d_cont_pp, parallax_index_px) across the 14 sequences. Positive
d_area with positive corr means "closing saves more area where parallax
is higher" — the regime-conditional representation choice claim.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PARALLAX_CSV = REPO / "results/07_Neuro/parallax_kitti.csv"
PERSEQ_CSV = REPO / "results/04_Ablations/table_close_vs_dilate_perseq_kitti_pilot.csv"

SHIPPED_KERNEL = 35


def pearson(x, y) -> tuple[float, float]:
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan"), float("nan")
    xm, ym = x[m], y[m]
    r = float(np.corrcoef(xm, ym)[0, 1])
    # 2-sided p via Fisher z on n>=4
    n = len(xm)
    if n < 4 or not np.isfinite(r) or abs(r) >= 1.0:
        return r, float("nan")
    z = 0.5 * np.log((1 + r) / (1 - r))
    se = 1.0 / np.sqrt(n - 3)
    # Two-sided z-test approximation
    from math import erf, sqrt
    p = 2.0 * (1.0 - 0.5 * (1.0 + erf(abs(z) / (se * sqrt(2.0)))))
    return r, p


def spearman(x, y) -> tuple[float, float]:
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan"), float("nan")
    rx = pd.Series(x[m]).rank().to_numpy()
    ry = pd.Series(y[m]).rank().to_numpy()
    return pearson(rx, ry)


def main():
    parallax = pd.read_csv(PARALLAX_CSV, comment="#")
    parallax["sequence"] = parallax["sequence"].astype(str).str.zfill(4)
    perseq = pd.read_csv(PERSEQ_CSV)
    perseq["sequence"] = perseq["sequence"].astype(str).str.zfill(4)

    # Shipped baseline per sequence (dilate@35).
    shipped = (perseq[(perseq["op"] == "dilate")
                      & (perseq["kernel"] == SHIPPED_KERNEL)]
               .set_index("sequence"))
    if shipped.empty:
        raise SystemExit("[52] shipped baseline (dilate@35) not in perseq CSV")

    kernels = sorted(perseq[perseq["op"] == "close"]["kernel"].unique().tolist())

    rows = []
    for k in kernels:
        close_k = (perseq[(perseq["op"] == "close")
                          & (perseq["kernel"] == k)]
                   .set_index("sequence"))
        for seq in shipped.index:
            if seq not in close_k.index:
                continue
            row = {
                "sequence": seq,
                "close_kernel": int(k),
                "parallax_index_px": float(
                    parallax.loc[parallax["sequence"] == seq,
                                 "parallax_index_px"].iloc[0]),
                "shipped_area_%": float(shipped.loc[seq, "mean_roi_area_%"]),
                "shipped_containment_%": float(
                    shipped.loc[seq, "containment_%"]),
                "close_area_%": float(close_k.loc[seq, "mean_roi_area_%"]),
                "close_containment_%": float(
                    close_k.loc[seq, "containment_%"]),
            }
            row["d_area_pp"] = row["shipped_area_%"] - row["close_area_%"]
            row["d_cont_pp"] = (row["shipped_containment_%"]
                                - row["close_containment_%"])
            rows.append(row)
    df = pd.DataFrame(rows)

    # Correlations per closing kernel.
    corr_rows = []
    for k in kernels:
        sub = df[df["close_kernel"] == k].dropna(subset=["parallax_index_px"])
        rp_a, pp_a = pearson(sub["parallax_index_px"], sub["d_area_pp"])
        rs_a, ps_a = spearman(sub["parallax_index_px"], sub["d_area_pp"])
        rp_c, pp_c = pearson(sub["parallax_index_px"], sub["d_cont_pp"])
        rs_c, ps_c = spearman(sub["parallax_index_px"], sub["d_cont_pp"])
        corr_rows.append({
            "close_kernel": int(k),
            "n_seqs": int(len(sub)),
            "pearson_d_area_vs_parallax": rp_a,
            "pearson_p": pp_a,
            "spearman_d_area_vs_parallax": rs_a,
            "spearman_p": ps_a,
            "pearson_d_cont_vs_parallax": rp_c,
            "pearson_p_cont": pp_c,
            "spearman_d_cont_vs_parallax": rs_c,
            "spearman_p_cont": ps_c,
        })
    corr_df = pd.DataFrame(corr_rows)

    out_dir = REPO / "results/07_Neuro"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "table_closing_vs_parallax_perseq.csv", index=False)
    corr_df.to_csv(out_dir / "table_closing_vs_parallax_correlation.csv",
                   index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 200)
    print("=" * 96)
    print("PER-SEQUENCE (close@45 vs shipped dilate@35 — the 0019 winner)")
    print("=" * 96)
    p45 = df[df["close_kernel"] == 45].sort_values(
        "parallax_index_px", ascending=False)
    print(p45[[
        "sequence", "parallax_index_px",
        "shipped_containment_%", "shipped_area_%",
        "close_containment_%", "close_area_%",
        "d_cont_pp", "d_area_pp",
    ]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n" + "=" * 96)
    print("CORRELATIONS  (across 14 sequences, per closing kernel)")
    print("=" * 96)
    print(corr_df.to_string(index=False,
                            float_format=lambda x: f"{x:.3f}"))

    print("\n" + "-" * 96)
    print("REGIME-LAW CHECK  (positive Pearson r on d_area_vs_parallax ==")
    print("  closing saves MORE area on higher-parallax sequences)")
    for _, r in corr_df.iterrows():
        verdict = ("PASS" if r["pearson_d_area_vs_parallax"] > 0.5
                   and r["pearson_p"] < 0.05
                   else "weak" if r["pearson_d_area_vs_parallax"] > 0.3
                   else "FAIL")
        print(f"  close@{int(r['close_kernel']):3d}  "
              f"r={r['pearson_d_area_vs_parallax']:+.3f}  "
              f"p={r['pearson_p']:.3f}  spearman rho="
              f"{r['spearman_d_area_vs_parallax']:+.3f}  -> {verdict}")

    print(f"\nSaved -> {out_dir / 'table_closing_vs_parallax_perseq.csv'}")
    print(f"Saved -> {out_dir / 'table_closing_vs_parallax_correlation.csv'}")


if __name__ == "__main__":
    main()
