"""E3 (extended) - Self-assessment: is the retention signal independent of ROI area?

Follow-up to 42_self_assessment.py. The raw Spearman rho = +0.609 between
mean_area_pct and retention_pct is suggestive but potentially tautological
(a box covering the whole frame preserves mAP by construction).

This script computes:
  1. Raw Spearman + Bonferroni-corrected p-values across all predictors
  2. Partial Spearman correlations controlling for mean_area_pct
  3. Whether any statistic explains variance in retention BEYOND area

Pre-registered stricter gate (this analysis):
  A predictor "survives" if |partial rho| > 0.5 with corrected p < 0.05.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, rankdata

REPO = Path('.')
gate_csv = REPO / 'results' / 'probe_v2_0_test_split_diag_v2_0.csv'
retention_csv = REPO / 'results' / '02_Accuracy_Logs' / 'table_accuracy_retention_kitti_per_seq.csv'

gate = pd.read_csv(gate_csv, comment='#')
ret = pd.read_csv(retention_csv, comment='#')
gate['seq_int'] = gate['seq'].astype(int)
merged = gate.merge(ret, left_on='seq_int', right_on='sequence', how='inner')
assert len(merged) == 14

predictors = [
    'median_area_pct',
    'mean_area_pct',
    'median_sparsity',
    'mean_sparsity',
    'median_n_contours',
    'median_largest_frac',
    'p95_largest_frac',
    'median_gate_ms',
]
y = merged['retention_pct'].values
area = merged['mean_area_pct'].values


def partial_spearman(x, y, z):
    """Partial Spearman correlation of x and y controlling for z.

    Standard formula on rank-transformed variables via the linear partial
    correlation identity: rho_xy.z = (rho_xy - rho_xz*rho_yz) / sqrt((1-rho_xz^2)(1-rho_yz^2))
    """
    rx = rankdata(x)
    ry = rankdata(y)
    rz = rankdata(z)
    rho_xy = np.corrcoef(rx, ry)[0, 1]
    rho_xz = np.corrcoef(rx, rz)[0, 1]
    rho_yz = np.corrcoef(ry, rz)[0, 1]
    denom = np.sqrt(max(1e-12, (1 - rho_xz ** 2) * (1 - rho_yz ** 2)))
    return (rho_xy - rho_xz * rho_yz) / denom


# Raw + Bonferroni
n_tests = len(predictors)
print("=== Raw Spearman vs retention_pct ===")
print(f"n_predictors_tested = {n_tests}, Bonferroni-corrected alpha = 0.05/{n_tests} = {0.05/n_tests:.4f}")
print(f"{'predictor':<25s} {'rho':>8s} {'p_raw':>10s} {'p_bonf':>10s} {'survives?':>12s}")
raw_rows = []
for col in predictors:
    x = merged[col].values
    if np.std(x) == 0:
        continue
    rho, p = spearmanr(x, y)
    p_bonf = min(1.0, p * n_tests)
    survives = p_bonf < 0.05
    raw_rows.append({'predictor': col, 'rho_raw': rho, 'p_raw': p,
                     'p_bonferroni': p_bonf, 'survives_bonf': survives})
    print(f"{col:<25s} {rho:>+8.3f} {p:>10.4f} {p_bonf:>10.4f} {str(survives):>12s}")

print("\n=== Partial Spearman vs retention_pct, controlling for mean_area_pct ===")
print(f"{'predictor':<25s} {'partial_rho':>12s} {'note':>30s}")
partial_rows = []
for col in predictors:
    if col == 'mean_area_pct':
        continue
    x = merged[col].values
    if np.std(x) == 0:
        continue
    prho = partial_spearman(x, y, area)
    partial_rows.append({'predictor': col, 'partial_rho_vs_area': prho})
    tag = "SURVIVES ( > 0.5)" if abs(prho) > 0.5 else ""
    print(f"{col:<25s} {prho:>+12.3f} {tag:>30s}")

print("\n=== Verdict ===")
best_raw = max(raw_rows, key=lambda r: abs(r['rho_raw']))
best_partial = max(partial_rows, key=lambda r: abs(r['partial_rho_vs_area']))
print(f"Best raw: {best_raw['predictor']}  rho={best_raw['rho_raw']:+.3f}  "
      f"p_bonf={best_raw['p_bonferroni']:.4f}  "
      f"survives_Bonf={best_raw['survives_bonf']}")
print(f"Best partial (given area): {best_partial['predictor']}  "
      f"partial_rho={best_partial['partial_rho_vs_area']:+.3f}")

if best_raw['survives_bonf']:
    print("\nRaw correlation survives multiple-comparison correction.")
else:
    print("\nRaw correlation does NOT survive Bonferroni. Report as exploratory.")

if abs(best_partial['partial_rho_vs_area']) > 0.5:
    print("At least one statistic predicts retention INDEPENDENTLY of area.")
    print(f"--> Novel self-assessment claim is defensible (via {best_partial['predictor']}).")
else:
    print("No statistic survives partialling out area.")
    print("--> Reduce claim to: 'mean ROI area is a runtime proxy for retention'.")

out_raw = REPO / 'results' / '07_Neuro' / 'table_e3_partial_correlations.csv'
out_raw.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(raw_rows).to_csv(out_raw, index=False)
out_partial = REPO / 'results' / '07_Neuro' / 'table_e3_partial_correlations_controlled.csv'
pd.DataFrame(partial_rows).to_csv(out_partial, index=False)
print(f"\nWrote {out_raw}")
print(f"Wrote {out_partial}")
