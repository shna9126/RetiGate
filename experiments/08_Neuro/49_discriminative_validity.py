"""E-A: discriminative validity of parallax index vs raw motion magnitude.

Pre-registered success:
  residual survives partial correlation against total flow (|rho_partial|>0.4)
  AND total flow does NOT survive partial correlation against residual.
That is the mechanistic claim: failure is caused by motion the global model
cannot explain, not by motion being large.

Inputs:
  results/07_Neuro/parallax_{kitti,mot17,davis,middlebury}.csv (each carries
  the columns parallax_index_px, explained_flow_px, total_flow_px,
  mean_area_pct after the 44_parallax_index.py update).

Outputs:
  results/07_Neuro/table_discriminative_validity.csv
  results/07_Neuro/table_discriminative_threshold_sweep.csv
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, rankdata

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
combined = combined.dropna(subset=['parallax_index_px', 'total_flow_px',
                                    'explained_flow_px', 'mean_area_pct'])
print(f'n_total = {len(combined)}  '
      f'(dataset counts: {combined["dataset"].value_counts().to_dict()})')

PREDICTORS = {
    'residual (parallax)': 'parallax_index_px',
    'explained (camera speed)': 'explained_flow_px',
    'total (raw flow)': 'total_flow_px',
}


def partial_spearman(x, y, z):
    """Partial Spearman rho of x,y controlling for z (rank-linear identity)."""
    rx = rankdata(x); ry = rankdata(y); rz = rankdata(z)
    r_xy = np.corrcoef(rx, ry)[0, 1]
    r_xz = np.corrcoef(rx, rz)[0, 1]
    r_yz = np.corrcoef(ry, rz)[0, 1]
    denom = np.sqrt(max(1e-12, (1 - r_xz ** 2) * (1 - r_yz ** 2)))
    return (r_xy - r_xz * r_yz) / denom


y = combined['mean_area_pct'].values

# 1. Raw Spearman for each predictor
print('\n=== Raw Spearman vs mean_area_pct ===')
raw_rows = []
for name, col in PREDICTORS.items():
    x = combined[col].values
    rho, p = spearmanr(x, y)
    raw_rows.append({'predictor': name, 'column': col,
                     'rho_raw': rho, 'p_raw': p})
    print(f'  {name:<28s} rho = {rho:+.3f}  p = {p:.4g}')

# 2. Partial Spearman: each predictor controlling for one of the others
print('\n=== Partial Spearman rho(predictor, area | control) ===')
partial_rows = []
for name_x, col_x in PREDICTORS.items():
    for name_z, col_z in PREDICTORS.items():
        if col_x == col_z:
            continue
        p_rho = partial_spearman(combined[col_x].values, y,
                                  combined[col_z].values)
        partial_rows.append({'x': name_x, 'controlling_for': name_z,
                             'partial_rho': p_rho})
        print(f'  x = {name_x:<28s} | z = {name_z:<28s}  '
              f'partial_rho = {p_rho:+.3f}')

# 3. Threshold sweep for each predictor
print('\n=== Sufficient-condition sweep (predictor <= t --> area < 60%) ===')
grid = np.round(np.arange(0.1, 1.55, 0.05), 3)
sweep_rows = []
for name, col in PREDICTORS.items():
    print(f'\n  predictor: {name}')
    print(f'    {"t":>6s}  {"n<=t":>6s}  {"n_compact":>10s}  {"rate":>6s}')
    hits_plateau = True
    plateau_end = None
    for t in grid:
        below = combined[combined[col] <= t]
        n_below = len(below)
        n_compact = int((below['mean_area_pct'] < 60).sum())
        rate = n_compact / n_below if n_below else float('nan')
        sweep_rows.append({'predictor': name, 'column': col, 'threshold_px': t,
                           'n_below': n_below, 'n_compact': n_compact,
                           'rate': rate})
        tag = ''
        if rate == 1.0 and n_below > 0:
            plateau_end = t
        elif n_below > 0 and hits_plateau:
            hits_plateau = False
            tag = f'  <- boundary breaks at t={t:.2f}'
        if t <= 0.6:  # limit console
            print(f'    {t:>6.2f}  {n_below:>6d}  {n_compact:>10d}  '
                  f'{rate:>6.2f}{tag}')
    print(f'    Plateau end (last t with 100% success): {plateau_end}')

# 4. Verdict
print('\n=== VERDICT ===')
best_partial_for_residual = min(
    (r for r in partial_rows if r['x'] == 'residual (parallax)'),
    key=lambda r: abs(r['partial_rho'])
)
best_partial_for_total = min(
    (r for r in partial_rows if r['x'] == 'total (raw flow)'),
    key=lambda r: abs(r['partial_rho'])
)
print(f'  residual worst partial (given other controls):  '
      f'partial_rho = {best_partial_for_residual["partial_rho"]:+.3f}  '
      f'(controlling for {best_partial_for_residual["controlling_for"]})')
print(f'  total worst partial:  '
      f'partial_rho = {best_partial_for_total["partial_rho"]:+.3f}  '
      f'(controlling for {best_partial_for_total["controlling_for"]})')

res_survives = abs(best_partial_for_residual['partial_rho']) > 0.4
tot_collapses = abs(best_partial_for_total['partial_rho']) < 0.4
print()
if res_survives and tot_collapses:
    print('PASS: residual retains predictive power after controlling for magnitude.')
    print('The mechanism is model-mismatch, not motion magnitude.')
elif res_survives:
    print('MIXED: residual survives but total flow also retains some power.')
    print('Both signals matter; the residual framing is still defensible but weaker.')
else:
    print('FAIL: residual does not survive partialling out magnitude.')
    print('Parallax framing collapses to a proxy for camera speed / raw flow.')

# 5. Save
out_raw = IN_DIR / 'table_discriminative_raw.csv'
pd.DataFrame(raw_rows).to_csv(out_raw, index=False)
out_partial = IN_DIR / 'table_discriminative_partial.csv'
pd.DataFrame(partial_rows).to_csv(out_partial, index=False)
out_sweep = IN_DIR / 'table_discriminative_threshold_sweep.csv'
pd.DataFrame(sweep_rows).to_csv(out_sweep, index=False)
print(f'\nWrote {out_raw}')
print(f'Wrote {out_partial}')
print(f'Wrote {out_sweep}')

# 6. Figure
try:
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Panel A: scatter vs each predictor
    ax = axes[0]
    colors = {'residual (parallax)': '#c0392b',
              'explained (camera speed)': '#2980b9',
              'total (raw flow)': '#27ae60'}
    markers = {'residual (parallax)': 'o',
               'explained (camera speed)': 's',
               'total (raw flow)': '^'}
    for name, col in PREDICTORS.items():
        ax.scatter(combined[col], combined['mean_area_pct'],
                   c=colors[name], marker=markers[name], s=35, alpha=0.55,
                   edgecolors='white', linewidth=0.4, label=name)
    ax.set_xlabel('Predictor value (px)')
    ax.set_ylabel('Mean ROI area (%)')
    ax.set_title(f'Pooled n = {len(combined)} sequences')
    ax.set_xlim(-0.2, 10)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.3)

    # Panel B: sufficient-condition rate curves
    ax = axes[1]
    sweep_df = pd.DataFrame(sweep_rows)
    for name, col in PREDICTORS.items():
        sub = sweep_df[sweep_df.predictor == name]
        ax.plot(sub['threshold_px'], sub['rate'] * 100,
                marker=markers[name], color=colors[name], linewidth=2,
                markersize=5, label=name)
    ax.axhline(100, color='k', linestyle=':', linewidth=0.6, alpha=0.5)
    ax.set_xlabel('Threshold t (px)')
    ax.set_ylabel('P(ROI < 60% | predictor <= t)  [%]')
    ax.set_title('Sufficient-condition rate vs threshold')
    ax.set_xlim(0.1, 1.55)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_fig = REPO / 'figures' / 'fig_discriminative_validity.png'
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150, bbox_inches='tight')
    print(f'Wrote {out_fig}')
except Exception as e:
    print(f'plot skipped: {e}')
