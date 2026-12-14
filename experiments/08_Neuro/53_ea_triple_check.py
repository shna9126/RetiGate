"""E-A follow-up: triple check on the 7 plateau sequences.

The paper draft (2026-08-16) claimed residual > total for the mechanism
because static-camera sequences with moving foreground have total ~= 0
yet large ROI. That claim needs data: check the (residual, explained,
total, area) triples for the 7 plateau sequences and for any sequence
with low residual + large ROI to see which mechanism actually explains
what.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

REPO = Path('.')
IN_DIR = REPO / 'results' / '07_Neuro'
DATASETS = ['kitti', 'mot17', 'davis', 'middlebury']

frames = []
for d in DATASETS:
    df = pd.read_csv(IN_DIR / f'parallax_{d}.csv', comment='#')
    df['dataset'] = d
    frames.append(df)
combined = pd.concat(frames, ignore_index=True).dropna(
    subset=['parallax_index_px', 'total_flow_px', 'explained_flow_px',
            'mean_area_pct'])

print('=== Plateau sequences (residual <= 0.30 px) ===')
plateau = combined[combined['parallax_index_px'] <= 0.30].sort_values(
    'parallax_index_px')
cols = ['dataset', 'sequence', 'parallax_index_px', 'explained_flow_px',
        'total_flow_px', 'mean_area_pct', 'median_inlier_frac',
        'median_matches']
print(plateau[cols].to_string(index=False))

# For each plateau seq, is total_flow separately below the threshold too?
print('\n=== Are these seqs ALSO low-total? ===')
for _, r in plateau.iterrows():
    tag_r = 'yes' if r['parallax_index_px'] <= 0.30 else 'no'
    tag_t = 'yes' if r['total_flow_px'] <= 0.30 else 'no'
    tag_e = 'yes' if r['explained_flow_px'] <= 0.30 else 'no'
    print(f'  {r["dataset"]:<10s} {str(r["sequence"]):<20s}  '
          f'resid<=0.3={tag_r:3s}  total<=0.3={tag_t:3s}  '
          f'explained<=0.3={tag_e:3s}  area={r["mean_area_pct"]:.1f}%')

# Cross-check: sequences with LOW residual (<=0.30) but HIGH total (>0.30)
# would be the mechanistic proof. Do any exist?
below_resid_high_total = combined[
    (combined['parallax_index_px'] <= 0.30) &
    (combined['total_flow_px'] > 0.30)]
print(f'\n=== Sequences with residual <= 0.30 AND total > 0.30 '
      f'(the mechanistic-difference set) ===')
print(f'Count: {len(below_resid_high_total)}')
if len(below_resid_high_total):
    print(below_resid_high_total[cols].to_string(index=False))
else:
    print('  NONE. The 7 plateau seqs are simultaneously low-residual, low-explained,')
    print('  AND low-total. Residual does not separate what total cannot in this pool.')

# Complementary: sequences with LOW total (<=0.30) but HIGH residual (>0.30)
# would show total under-reporting motion because RANSAC foreground contamination
# inflates residual.
high_resid_low_total = combined[
    (combined['parallax_index_px'] > 0.30) &
    (combined['total_flow_px'] <= 0.30)]
print(f'\n=== Sequences with total <= 0.30 AND residual > 0.30 '
      f'(RANSAC-contamination set) ===')
print(f'Count: {len(high_resid_low_total)}')
if len(high_resid_low_total):
    print(high_resid_low_total[cols].to_string(index=False))

# Bottom line: where do the sufficient-condition results actually come from?
print('\n=== Sequences with LARGE ROI (>=80%) and their triples ===')
print(f'{"dataset":<10s}{"seq":<20s}{"resid":>7s}{"expl":>7s}{"tot":>7s}{"area":>7s}')
big_roi = combined[combined['mean_area_pct'] >= 80].sort_values('total_flow_px')
for _, r in big_roi.head(15).iterrows():
    print(f'{r["dataset"]:<10s}{str(r["sequence"]):<20s}'
          f'{r["parallax_index_px"]:>7.3f}'
          f'{r["explained_flow_px"]:>7.3f}'
          f'{r["total_flow_px"]:>7.3f}'
          f'{r["mean_area_pct"]:>7.1f}')

print('\n=== Verdict ===')
print('If the "residual > total" mechanism has empirical support in this pool,')
print('we should see sequences where residual and total disagree in direction.')
print('If instead all three predictors move together, the claim is empirical,')
print('not mechanistic: "residual is the correct scene-intrinsic quantity, and')
print('among the sequences we observed, residual, explained, and total are')
print('correlated enough that we cannot separate them mechanistically."')
