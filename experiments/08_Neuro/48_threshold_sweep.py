"""Robustness of the low-parallax sufficient condition.

Sweep the parallax threshold t from 0.1 to 1.0 px and record, at each t:
  - n_below       = number of sequences with parallax <= t
  - n_compact     = number of those with mean ROI area < 60%
  - success_rate  = n_compact / n_below (the sufficient-condition rate)

A clean boundary shows success_rate = 1.0 for all t up to some t*, then drops.
A knife-edge at 0.3 px shows success_rate = 1.0 only at t = 0.3 and lower.

Also lists the sequences that anchor the claim explicitly.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

REPO = Path('.')
IN = REPO / 'results' / '07_Neuro' / 'table_parallax_envelope.csv'
df = pd.read_csv(IN)
df = df.dropna(subset=['parallax_index_px', 'mean_area_pct'])
print(f'n_total = {len(df)}')

AREA_THR = 60.0
grid = np.round(np.arange(0.1, 1.01, 0.05), 3)

rows = []
for t in grid:
    below = df[df['parallax_index_px'] <= t]
    n_below = len(below)
    n_compact = int((below['mean_area_pct'] < AREA_THR).sum())
    rate = n_compact / n_below if n_below else float('nan')
    rows.append({'threshold_px': t, 'n_below': n_below,
                 'n_compact_below': n_compact, 'success_rate': rate})
sweep = pd.DataFrame(rows)
print('\n=== Threshold sweep: parallax <= t --> ROI area < 60% ===')
for _, r in sweep.iterrows():
    tag = ' OK' if r['success_rate'] == 1.0 else ' break'
    print(f"  t = {r['threshold_px']:.2f}  n_below = {int(r['n_below']):>2d}  "
          f"n_compact = {int(r['n_compact_below']):>2d}  rate = {r['success_rate']:.2f}"
          f"  {tag}")

# Explicit list of the seven anchoring sequences
anchor = df[df['parallax_index_px'] <= 0.3].sort_values('parallax_index_px')
print('\n=== Sequences with parallax <= 0.3 px (anchoring the sufficient condition) ===')
print(anchor[['dataset', 'sequence', 'parallax_index_px', 'mean_area_pct']]
      .to_string(index=False))
print(f'\nDataset breakdown among these {len(anchor)} sequences:')
print(anchor['dataset'].value_counts().to_string())

# Where does the boundary break?
first_break = sweep[sweep['success_rate'] < 1.0].head(1)
if not first_break.empty:
    tb = float(first_break['threshold_px'].values[0])
    print(f'\nBoundary breaks at t = {tb:.2f} px (first exception admitted).')
    # What is the first non-compact sequence that gets added?
    admitted = df[(df['parallax_index_px'] <= tb) &
                  (df['mean_area_pct'] >= AREA_THR)]
    print('First non-compact sequence admitted:')
    print(admitted[['dataset', 'sequence', 'parallax_index_px',
                    'mean_area_pct']].to_string(index=False))

# Save
out_csv = REPO / 'results' / '07_Neuro' / 'table_threshold_sweep.csv'
sweep.to_csv(out_csv, index=False)
print(f'\nWrote {out_csv}')

# Plot
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(sweep['threshold_px'], sweep['success_rate'] * 100,
        'o-', color='#c0392b', linewidth=2, markersize=6,
        label='Sufficient-condition rate\n(ROI area < 60%)')
ax2 = ax.twinx()
ax2.bar(sweep['threshold_px'], sweep['n_below'],
        width=0.03, alpha=0.25, color='#2980b9',
        label='Cumulative n (below threshold)')
ax.axhline(100, color='k', linestyle=':', linewidth=0.8, alpha=0.5)
ax.set_xlabel('Parallax threshold t (px)')
ax.set_ylabel('P(ROI < 60% | parallax <= t)  [%]', color='#c0392b')
ax2.set_ylabel('n sequences (bars)', color='#2980b9')
ax.tick_params(axis='y', labelcolor='#c0392b')
ax2.tick_params(axis='y', labelcolor='#2980b9')
ax.set_ylim(0, 105)
ax.set_title(f'Robustness of the low-parallax sufficient condition '
             f'(pooled n={len(df)})')
ax.grid(True, alpha=0.3)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc='lower left', fontsize=8)
plt.tight_layout()
out_fig = REPO / 'figures' / 'fig_parallax_threshold_sweep.png'
out_fig.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out_fig, dpi=150, bbox_inches='tight')
print(f'Wrote {out_fig}')
