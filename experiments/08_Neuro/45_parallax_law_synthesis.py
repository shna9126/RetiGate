"""Cross-dataset parallax law: parallax index vs gate saturation.

Reads per-dataset parallax CSVs, joins on sequence, computes Spearman/Pearson
correlations pooled across all four datasets, and writes:
  - table_parallax_law.csv          (per-sequence combined table)
  - table_parallax_law_summary.csv  (correlation summary)
  - figures/fig_parallax_law.png    (headline figure)
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt

REPO = Path('.')
IN_DIR = REPO / 'results' / '07_Neuro'
DATASETS = ['kitti', 'mot17', 'davis', 'middlebury']

frames = []
for d in DATASETS:
    fp = IN_DIR / f'parallax_{d}.csv'
    if not fp.exists():
        print(f'MISSING {fp}')
        continue
    df = pd.read_csv(fp, comment='#')
    df['dataset'] = d
    frames.append(df)
combined = pd.concat(frames, ignore_index=True)
combined = combined.dropna(subset=['parallax_index_px', 'mean_area_pct'])
print(f'Total sequences with valid data: {len(combined)}')
print(combined.groupby('dataset').size())

# Correlations pooled and per-dataset
def report(y_col: str, title: str):
    print(f'\n=== {title} ===')
    for d in DATASETS + ['ALL']:
        sub = combined if d == 'ALL' else combined[combined.dataset == d]
        if len(sub) < 3:
            continue
        rho, pv = spearmanr(sub['parallax_index_px'], sub[y_col])
        r, _ = pearsonr(sub['parallax_index_px'], sub[y_col])
        print(f'  {d:<12s}  n={len(sub):>3d}  spearman={rho:+.3f} (p={pv:.4g})  '
              f'pearson={r:+.3f}')

report('mean_area_pct', 'Parallax index vs mean ROI area (%)')
report('mean_sparsity', 'Parallax index vs mean pixel sparsity')

# Write combined table
out_table = IN_DIR / 'table_parallax_law.csv'
combined[['dataset', 'sequence', 'parallax_index_px', 'parallax_p90_px',
          'median_inlier_frac', 'mean_area_pct', 'mean_sparsity',
          'n_frames', 'n_pairs_used']].to_csv(out_table, index=False)
print(f'\nWrote {out_table}')

# Summary CSV
rows = []
for y_col in ['mean_area_pct', 'mean_sparsity']:
    for d in DATASETS + ['ALL']:
        sub = combined if d == 'ALL' else combined[combined.dataset == d]
        if len(sub) < 3:
            continue
        rho, pv = spearmanr(sub['parallax_index_px'], sub[y_col])
        r, _ = pearsonr(sub['parallax_index_px'], sub[y_col])
        rows.append({'y': y_col, 'dataset': d, 'n': len(sub),
                     'spearman_rho': rho, 'spearman_p': pv, 'pearson_r': r})
summary = pd.DataFrame(rows)
out_summary = IN_DIR / 'table_parallax_law_summary.csv'
summary.to_csv(out_summary, index=False)
print(f'Wrote {out_summary}')

# Headline figure: parallax vs mean_area_pct, coloured by dataset
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
colors = {'kitti': '#c0392b', 'mot17': '#2980b9',
          'davis': '#27ae60', 'middlebury': '#8e44ad'}
markers = {'kitti': 'o', 'mot17': 's', 'davis': '^', 'middlebury': 'D'}

for ax_i, (y_col, ylabel) in enumerate([
    ('mean_area_pct', 'Mean ROI area (%)'),
    ('mean_sparsity', 'Mean pixel sparsity'),
]):
    for d in DATASETS:
        sub = combined[combined.dataset == d]
        if sub.empty:
            continue
        ax[ax_i].scatter(sub['parallax_index_px'], sub[y_col],
                         c=colors[d], marker=markers[d], s=45,
                         alpha=0.75, edgecolors='white', linewidth=0.5,
                         label=f'{d.upper()} (n={len(sub)})')
    ax[ax_i].set_xlabel('Parallax index (px, median residual after homography)')
    ax[ax_i].set_ylabel(ylabel)
    rho_all, _ = spearmanr(combined['parallax_index_px'], combined[y_col])
    ax[ax_i].set_title(f'{ylabel}\npooled Spearman rho = {rho_all:+.3f}, n={len(combined)}')
    ax[ax_i].legend(fontsize=8, loc='best')
    ax[ax_i].grid(True, alpha=0.3)
    if y_col == 'mean_area_pct':
        ax[ax_i].axhline(100, color='k', linestyle=':', linewidth=0.8, alpha=0.5)

plt.tight_layout()
out_fig = REPO / 'figures' / 'fig_parallax_law.png'
out_fig.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
print(f'Wrote {out_fig}')
