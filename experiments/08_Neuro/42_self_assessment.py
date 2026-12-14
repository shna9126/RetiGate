"""E3 — Self-assessment analysis.

Hypothesis (V3_NEURO.md): OMS activation statistics predict per-sequence mAP
retention, giving a training-free runtime signal for when gating is unsafe.

Success gate (pre-registered): |Spearman rho| > 0.6 between at least one
gate statistic and per-sequence retention.

Data:
  X: per-sequence gate diagnostics from probe_v2_0_test_split_diag_v2_0.csv
     (median_area_pct, mean_area_pct, median_sparsity, median_n_contours,
      median_largest_frac, p95_largest_frac)
  y: per-sequence mAP retention from
     results/02_Accuracy_Logs/table_accuracy_retention_kitti_per_seq.csv
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr

REPO = Path('.')
gate_csv = REPO / 'results' / 'probe_v2_0_test_split_diag_v2_0.csv'
retention_csv = REPO / 'results' / '02_Accuracy_Logs' / 'table_accuracy_retention_kitti_per_seq.csv'

gate = pd.read_csv(gate_csv, comment='#')
ret = pd.read_csv(retention_csv, comment='#')

# Normalise sequence key: gate 'seq' is 0007..0020 as strings with leading zeros;
# retention 'sequence' is 7..20 as ints.
gate['seq_int'] = gate['seq'].astype(int)
merged = gate.merge(ret, left_on='seq_int', right_on='sequence', how='inner')
print(f'Merged sequences: {len(merged)}')
assert len(merged) == 14, 'Expected 14 test-split sequences'

# Also compute derived diagnostics not in the raw CSV.
merged['frac_frames_100pct_roi'] = (
    (merged['mean_area_pct'] > 99.0).astype(float)
)

# Candidate predictors of retention (per V3_NEURO.md E3).
predictors = [
    'median_area_pct',
    'mean_area_pct',
    'median_sparsity',
    'mean_sparsity',
    'median_n_contours',
    'median_largest_frac',
    'p95_largest_frac',
    'fallback_hit_rate',
    'median_gate_ms',
]
y = merged['retention_pct'].values

print('\n=== Spearman correlations vs retention_pct ===')
print(f'{"predictor":<25s} {"rho":>8s} {"p":>10s} {"pearson_r":>10s}')
results = []
for col in predictors:
    if col not in merged.columns:
        print(f'{col:<25s} MISSING')
        continue
    x = merged[col].values
    if np.std(x) == 0:
        print(f'{col:<25s} constant (skip)')
        continue
    rho, p = spearmanr(x, y)
    r, _ = pearsonr(x, y)
    results.append((col, rho, p, r))
    print(f'{col:<25s} {rho:>+8.3f} {p:>10.4f} {r:>+10.3f}')

print('\n=== Per-sequence table (sorted by retention_pct) ===')
print_cols = ['seq', 'retention_pct', 'median_area_pct', 'median_sparsity',
              'median_n_contours', 'median_largest_frac', 'p95_largest_frac']
show = merged[print_cols].sort_values('retention_pct').reset_index(drop=True)
for _, row in show.iterrows():
    print(f'  seq {row["seq"]}  retention={row["retention_pct"]:6.2f}%  '
          f'area_med={row["median_area_pct"]:6.2f}%  '
          f'spars_med={row["median_sparsity"]:.4f}  '
          f'nc_med={row["median_n_contours"]:5.1f}  '
          f'lgst_med={row["median_largest_frac"]*100:5.2f}%  '
          f'lgst_p95={row["p95_largest_frac"]*100:5.2f}%')

# Verdict per the pre-registered criterion
best = max(results, key=lambda t: abs(t[1]))
print(f'\nBest single predictor: {best[0]}  Spearman rho = {best[1]:+.3f}  (p={best[2]:.4f})')
if abs(best[1]) > 0.6:
    print('PASS: |rho| > 0.6. The gate signals its own unreliability without labels.')
else:
    print('NULL: |rho| <= 0.6. Report as a null result per the pre-registration.')

# Write summary CSV
out = REPO / 'results' / '07_Neuro' / 'table_e3_self_assessment.csv'
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(results, columns=['predictor', 'spearman_rho', 'p_value', 'pearson_r']).to_csv(out, index=False)
merged_out = REPO / 'results' / '07_Neuro' / 'table_e3_per_seq.csv'
merged.to_csv(merged_out, index=False)
print(f'\nWrote {out}')
print(f'Wrote {merged_out}')
