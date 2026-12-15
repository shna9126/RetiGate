#!/usr/bin/env python3
"""Plot the matched-protocol frontier from tile_frontier_matched.csv (all points measured, none hard-coded)."""
import sys, re
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_csv(sys.argv[1], comment="#"); out = sys.argv[2]
fig, ax = plt.subplots(figsize=(7, 5))
for t, c, mk in [(8, "#27ae60", "o"), (16, "#c0392b", "s"), (32, "#8e44ad", "^")]:
    s = df[df.representation.str.match(fr"tile{t}_d\d+$")].copy()
    s["d"] = s.representation.str.extract(r"_d(\d+)").astype(int); s = s.sort_values("d")
    ax.plot(s.mean_active_area_pct, s.recall_cov95_pct, mk + "-", color=c, label=f"{t} px tiles (d = {', '.join(map(str, s.d))})")
for r, mk, lab in [("box", "*", "union box (shipped ROI, padded)"), ("box_raw", "P", "raw union box (no padding)")]:
    g = df[df.representation == r].iloc[0]
    ax.scatter(g.mean_active_area_pct, g.recall_cov95_pct, marker=mk, s=200, edgecolors="k", zorder=5, label=lab)
ax.set_xlabel("Mean covered area of frame (%)"); ax.set_ylabel("GT recall, coverage >= 95% (%)")
n = int(df.gt_boxes.iloc[0]); ax.set_title(f"Matched-protocol containment-area frontier (KITTI test, {n:,} GT boxes)")
ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right"); plt.tight_layout(); plt.savefig(out, dpi=200); print("wrote", out)
