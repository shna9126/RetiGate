"""Combine tile Pareto sweeps across tile sizes.

Reads table_tile_compute_map_{8px,32px}.csv and table_tile_compute_map.csv
(16 px default), extracts active fraction and GT containment recall at each
recorded dilation, and plots them against the union-box reference.
"""
from __future__ import annotations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

REPO = Path('.')
IN_DIR = REPO / 'results' / '07_Neuro'

SPECS = [
    ('8 px tiles', IN_DIR / 'table_tile_compute_map_8px.csv', '#27ae60', 'o'),
    ('16 px tiles', IN_DIR / 'table_tile_compute_map.csv', '#c0392b', 's'),
    ('32 px tiles', IN_DIR / 'table_tile_compute_map_32px.csv', '#8e44ad', '^'),
]

BOX_RECALL = 96.21
BOX_ACTIVE = 71.356


def load_curve(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, comment='#')
    rows = []
    dilations = sorted(
        int(c.replace('gt_recall_dil', ''))
        for c in df.columns
        if c.startswith('gt_recall_dil')
    )
    for d in dilations:
        n_col = f'gt_n_dil{d}'
        r_col = f'gt_recall_dil{d}'
        a_col = f'active_frac_dil{d}'
        if n_col not in df.columns or r_col not in df.columns or a_col not in df.columns:
            continue
        n = df[n_col].sum()
        recall = float(np.nansum(df[r_col] * df[n_col]) / max(1, n)) * 100
        active = float(df[a_col].mean()) * 100
        rows.append({'dilation': d, 'gt_boxes': int(n),
                     'recall_95': recall, 'active_pct': active})
    return pd.DataFrame(rows)


def main():
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    all_rows = []
    for label, path, color, marker in SPECS:
        if not path.exists():
            print(f'MISSING {path}')
            continue
        curve = load_curve(path)
        curve['tile_size'] = label
        all_rows.append(curve)
        ax.plot(curve['active_pct'], curve['recall_95'], marker + '-',
                color=color, linewidth=2, markersize=6, label=label)
        for _, row in curve.iterrows():
            ax.annotate(f"d={int(row['dilation'])}",
                        (row['active_pct'], row['recall_95']),
                        fontsize=7, alpha=0.65)
        print(f'\n=== {label} ===')
        print(curve.to_string(index=False))

    ax.scatter([BOX_ACTIVE], [BOX_RECALL], marker='*', s=220,
               color='#2980b9', edgecolors='k', linewidth=1.1,
               label='Union box baseline', zorder=5)
    ax.annotate('union box', (BOX_ACTIVE, BOX_RECALL), fontsize=8)
    ax.axhline(BOX_RECALL, color='#2980b9', linestyle=':', linewidth=0.8, alpha=0.55)
    ax.axvline(BOX_ACTIVE, color='#2980b9', linestyle=':', linewidth=0.8, alpha=0.55)
    ax.set_xlabel('Active fraction of frame (%)  ↓ better')
    ax.set_ylabel('GT containment recall @ 95% coverage (%)  ↑ better')
    ax.set_title('Tile granularity sweep vs union-box proposal\nKITTI test split, 36,481 GT boxes')
    ax.set_xlim(-2, 100)
    ax.set_ylim(-3, 103)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc='lower right')
    plt.tight_layout()

    out_fig = REPO / 'figures' / 'fig_tile_granularity_pareto.png'
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=150, bbox_inches='tight')
    print(f'\nWrote {out_fig}')

    if all_rows:
        out_csv = IN_DIR / 'table_tile_granularity_pareto.csv'
        pd.concat(all_rows, ignore_index=True).to_csv(out_csv, index=False)
        print(f'Wrote {out_csv}')


if __name__ == '__main__':
    main()
