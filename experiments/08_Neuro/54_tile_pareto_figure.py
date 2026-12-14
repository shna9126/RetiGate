"""Pareto plot: containment vs active fraction across dilations, with the
union-box operating point and the pixel-only lower bound.

Reads the wide-dilation sweep output from _tile_containment_wider.log and
produces figures/fig_tile_pareto.png.
"""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

REPO = Path('.')

# Numbers copied from the aggregate summary printed by 51_tile_compute_map.py
dilations = [0, 1, 2, 3, 4, 5, 6]
recall = [0.008, 0.347, 0.649, 0.801, 0.872, 0.911, 0.934]
active = [0.0850, 0.2835, 0.4350, 0.5472, 0.6310, 0.6953, 0.7459]

# Union box reference (from Table 1 + E-C aggregate)
box_recall = 0.9621
box_active = 0.7136

# Pixel lower bound
pix_active = 0.00435
pix_recall = 0.0  # a bare pixel mask has ~0 GT box 95%-covered

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot([a * 100 for a in active], [r * 100 for r in recall],
        'o-', color='#c0392b', linewidth=2, markersize=7,
        label='Tile grid (16 px), varying dilation')
for d, a, r in zip(dilations, active, recall):
    ax.annotate(f' d={d}', (a * 100, r * 100), fontsize=8, alpha=0.7)

ax.scatter([box_active * 100], [box_recall * 100],
           marker='s', s=140, color='#2980b9', edgecolors='k', linewidth=1.2,
           label=f'Union box (baseline)', zorder=5)
ax.annotate(' union box\n (baseline)',
            (box_active * 100, box_recall * 100),
            fontsize=8, alpha=0.85)

ax.scatter([pix_active * 100], [pix_recall * 100],
           marker='v', s=100, color='#27ae60', edgecolors='k', linewidth=1,
           label='Pixel mask (unused as proposal)')
ax.annotate(' pixel\n (0.44%)',
            (pix_active * 100, pix_recall * 100),
            fontsize=8, alpha=0.85)

ax.axhline(96.21, color='#2980b9', linestyle=':', linewidth=0.7, alpha=0.5,
           label='Box containment (96.21%)')

ax.set_xlabel('Active fraction of frame (%)  ↓ better')
ax.set_ylabel('GT-containment recall @ 95% coverage (%)  ↑ better')
ax.set_title('Tile grid vs union box: Pareto frontier for compute vs containment\n'
             f'KITTI 14 test seqs, {sum([len(recall)]) * 5211} GT boxes')
ax.set_xlim(-2, 90)
ax.set_ylim(-5, 105)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8, loc='lower right')

plt.tight_layout()
out_fig = REPO / 'figures' / 'fig_tile_pareto.png'
out_fig.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
print(f'Wrote {out_fig}')
