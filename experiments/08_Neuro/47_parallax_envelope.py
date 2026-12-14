"""Parallax operating envelope: 2D synthesis with foreground extent axis.

Runs:
  1. Merge parallax_{dataset}.csv with table_fg_extent.csv
  2. Fisher exact test on the parallax>1.5px vs area>=80% 2x2 contingency
  3. KITTI robustness: does rho survive dropping 0012 and 0015
  4. 2D scatter: parallax (x) vs fg_extent (y), colour = mean_area_pct
  5. Envelope figure: parallax vs mean_area_pct, threshold line at 1.5 px
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr, fisher_exact
import matplotlib.pyplot as plt

REPO = Path('.')
IN_DIR = REPO / 'results' / '07_Neuro'
DATASETS = ['kitti', 'mot17', 'davis', 'middlebury']

frames = []
for d in DATASETS:
    df = pd.read_csv(IN_DIR / f'parallax_{d}.csv', comment='#')
    df['dataset'] = d
    frames.append(df)
parallax = pd.concat(frames, ignore_index=True)
parallax = parallax.dropna(subset=['parallax_index_px', 'mean_area_pct'])
# KITTI writes sequences as strings like "0007" but pandas may cast to int on
# read; normalise both merge keys to strings.
parallax['sequence'] = parallax['sequence'].astype(str)

fg = pd.read_csv(IN_DIR / 'table_fg_extent.csv')
fg['sequence'] = fg['sequence'].astype(str)
# Left-pad KITTI seq ids to 4 chars for consistency with fg_extent
kitti_mask = parallax['dataset'] == 'kitti'
parallax.loc[kitti_mask, 'sequence'] = parallax.loc[kitti_mask, 'sequence'].str.zfill(4)

combined = parallax.merge(fg[['dataset', 'sequence', 'fg_extent']],
                          on=['dataset', 'sequence'], how='left')
print(f'Combined rows: {len(combined)}  (fg_extent present: {combined.fg_extent.notna().sum()})')

# ---------- 1. Threshold statistics on the 1.5 px vs 80% area envelope ----------
PARALLAX_THR = 1.5
AREA_THR = 80.0

high_p = combined['parallax_index_px'] > PARALLAX_THR
saturated = combined['mean_area_pct'] >= AREA_THR
ct = pd.crosstab(high_p, saturated, rownames=['parallax>1.5px'],
                 colnames=['ROI>=80%'])
print('\n=== 2x2 contingency (parallax>1.5px vs ROI>=80%) ===')
print(ct)
# Fisher exact on the 2x2 table
table = ct.reindex(index=[False, True], columns=[False, True], fill_value=0).values
odds, p_fisher = fisher_exact(table, alternative='greater')
print(f'Fisher exact (one-sided, high_parallax -> saturated): '
      f'odds ratio = {odds:.2f}, p = {p_fisher:.2e}')

# The one-sided empirical claim
above_thr = combined[combined['parallax_index_px'] > PARALLAX_THR]
n_above = len(above_thr)
n_above_sat = int((above_thr['mean_area_pct'] >= AREA_THR).sum())
print(f'Empirical: {n_above_sat}/{n_above} sequences with parallax > {PARALLAX_THR}px '
      f'have ROI area >= {AREA_THR}%.')
below_thr = combined[combined['parallax_index_px'] <= 0.3]
n_below = len(below_thr)
n_below_compact = int((below_thr['mean_area_pct'] < 60).sum())
print(f'Empirical: {n_below_compact}/{n_below} sequences with parallax <= 0.3px '
      f'have ROI area < 60%.')

# Name the exception: parallax > 1.5 but ROI < 80
exceptions = above_thr[above_thr['mean_area_pct'] < AREA_THR]
print(f'\nExceptions (parallax > {PARALLAX_THR}px AND ROI < {AREA_THR}%):')
print(exceptions[['dataset', 'sequence', 'parallax_index_px',
                  'mean_area_pct', 'fg_extent']].to_string(index=False))

# ---------- 2. KITTI robustness: drop 0012 and 0015 ----------
kitti = combined[combined.dataset == 'kitti'].copy()
kitti_no_outliers = kitti[~kitti['sequence'].isin(['0012', '0015'])]
print('\n=== KITTI robustness (dropping 0012 and 0015) ===')
rho_full, p_full = spearmanr(kitti['parallax_index_px'], kitti['mean_area_pct'])
rho_drop, p_drop = spearmanr(kitti_no_outliers['parallax_index_px'],
                              kitti_no_outliers['mean_area_pct'])
print(f'Full KITTI (n={len(kitti)}):  rho = {rho_full:+.3f}, p = {p_full:.4f}')
print(f'Drop 0012+0015 (n={len(kitti_no_outliers)}): rho = {rho_drop:+.3f}, p = {p_drop:.4f}')

# ---------- 3. 2D envelope: parallax + fg_extent -> saturation ----------
with_fg = combined.dropna(subset=['fg_extent'])
print(f'\n=== 2D correlations (n={len(with_fg)}) ===')
for x in ['parallax_index_px', 'fg_extent']:
    rho, p = spearmanr(with_fg[x], with_fg['mean_area_pct'])
    print(f'  {x:<20s} vs mean_area_pct: rho={rho:+.3f} p={p:.4g}')

# Multiple regression: mean_area_pct = a + b*parallax + c*fg_extent
from numpy.linalg import lstsq
X = np.column_stack([np.ones(len(with_fg)),
                     with_fg['parallax_index_px'].values,
                     with_fg['fg_extent'].values])
y = with_fg['mean_area_pct'].values
coefs, *_ = lstsq(X, y, rcond=None)
y_hat = X @ coefs
r2 = 1 - ((y - y_hat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print(f'Linear model (area = a + b*parallax + c*fg_extent):')
print(f'  a = {coefs[0]:+.2f},  b = {coefs[1]:+.2f} (per px parallax),  '
      f'c = {coefs[2]:+.2f} (per unit fg_extent)')
print(f'  R^2 = {r2:.3f}')

# ---------- 4. Save combined table ----------
out_table = IN_DIR / 'table_parallax_envelope.csv'
combined.to_csv(out_table, index=False)
print(f'\nWrote {out_table}')

# ---------- 5. Figures ----------
colors = {'kitti': '#c0392b', 'mot17': '#2980b9',
          'davis': '#27ae60', 'middlebury': '#8e44ad'}
markers = {'kitti': 'o', 'mot17': 's', 'davis': '^', 'middlebury': 'D'}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Panel A: parallax vs area with threshold envelope
ax = axes[0]
for d in DATASETS:
    sub = combined[combined.dataset == d]
    ax.scatter(sub['parallax_index_px'], sub['mean_area_pct'],
               c=colors[d], marker=markers[d], s=45, alpha=0.75,
               edgecolors='white', linewidth=0.5,
               label=f'{d.upper()} (n={len(sub)})')
ax.axvline(PARALLAX_THR, color='k', linestyle='--', linewidth=1, alpha=0.5)
ax.axhline(AREA_THR, color='k', linestyle='--', linewidth=1, alpha=0.5)
ax.text(PARALLAX_THR + 0.05, 5, f'parallax = {PARALLAX_THR} px',
        fontsize=8, alpha=0.7)
ax.text(0.05, AREA_THR + 1, f'area = {AREA_THR}%', fontsize=8, alpha=0.7)
ax.set_xlabel('Parallax index (px)')
ax.set_ylabel('Mean ROI area (%)')
ax.set_title(f'Threshold envelope\n{n_above_sat}/{n_above} above-threshold saturate; '
             f'Fisher p = {p_fisher:.1e}')
ax.legend(fontsize=8, loc='lower right')
ax.grid(True, alpha=0.3)

# Panel B: parallax vs fg_extent, colour = ROI area
ax = axes[1]
sc = ax.scatter(with_fg['parallax_index_px'], with_fg['fg_extent'] * 100,
                c=with_fg['mean_area_pct'], cmap='RdYlBu_r',
                s=45, alpha=0.85, edgecolors='k', linewidth=0.3,
                vmin=20, vmax=100)
plt.colorbar(sc, ax=ax, label='Mean ROI area (%)')
ax.set_xlabel('Parallax index (px)')
ax.set_ylabel('GT foreground extent (% of frame)')
ax.set_title(f'Two-axis operating envelope\nR^2 (linear) = {r2:.2f} on n={len(with_fg)}')
ax.grid(True, alpha=0.3)
# Annotate the four regime corners
ax.axvline(PARALLAX_THR, color='k', linestyle=':', linewidth=0.6, alpha=0.4)

plt.tight_layout()
out_fig = REPO / 'figures' / 'fig_parallax_envelope.png'
out_fig.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
print(f'Wrote {out_fig}')
