"""E-C: sparsity translation gap - pixel vs tile vs union-box.

For each KITTI test sequence, stream frames through RetinaCore and record,
per frame, the fraction of frame ACTIVE at three representation levels:

  pixel     = active_mask.mean()                          (post gate)
  tile_raw  = fraction of 16x16 tiles containing any active pixel
  tile_dil  = tile_raw dilated by one tile (Chebyshev neighbours)
  box       = union bounding-box area / frame area

Report per-sequence mean of each level, then aggregate. Also report the
"sparsity" (1 - coverage) at each level so the translation gap is legible:

  pixel_sparsity  ~ 99.5%           (motion event density)
  tile_sparsity   = ?               (compute-addressable representation)
  box_sparsity    ~ 16%             (fixed-input-detector coverage)

Grid: tile edge in pixels (default 16). Dilation: 1 tile in each direction.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from retigate import RetinaCore  # noqa: E402
from retigate.utils.provenance import git_hash  # noqa: E402

KITTI_IMG_DIR = REPO / 'data' / 'kitti' / 'data_tracking_image' / 'image_02'
KITTI_LBL_DIR = REPO / 'data' / 'kitti' / 'data_tracking_image' / 'label_02'
LABEL_MAPPING = {'Car': 0, 'Van': 0, 'Truck': 0, 'Tram': 0,
                 'Pedestrian': 1, 'Person_sitting': 1, 'Cyclist': 2}


def parse_kitti_labels(seq: str) -> pd.DataFrame:
    p = KITTI_LBL_DIR / f'{seq}.txt'
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, sep=' ', header=None, engine='python')
    df = df[[0, 2, 6, 7, 8, 9]]
    df.columns = ['frame', 'type', 'x1', 'y1', 'x2', 'y2']
    return df[df['type'].isin(LABEL_MAPPING)].copy()


def tile_mask_from_active(active_mask: np.ndarray, tile_px: int,
                          dilate_tiles: int) -> np.ndarray:
    """Return a (H, W) uint8 tile-mask at pixel resolution.

    A pixel is 1 if it lies in a tile (or dilated-tile neighbourhood) that
    contains any active pixel.
    """
    H, W = active_mask.shape
    Ht = (H + tile_px - 1) // tile_px
    Wt = (W + tile_px - 1) // tile_px
    m = active_mask.astype(np.uint8)
    pad_h = Ht * tile_px - H
    pad_w = Wt * tile_px - W
    if pad_h or pad_w:
        m = np.pad(m, ((0, pad_h), (0, pad_w)), mode='constant')
    grid = m.reshape(Ht, tile_px, Wt, tile_px).max(axis=(1, 3))
    if dilate_tiles > 0:
        k = 2 * dilate_tiles + 1
        grid = cv2.dilate(grid.astype(np.uint8),
                          np.ones((k, k), np.uint8))
    upsampled = np.repeat(np.repeat(grid, tile_px, axis=0),
                          tile_px, axis=1)
    return upsampled[:H, :W]


def gt_coverage(tile_mask_px: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Return per-GT-box coverage fraction: (intersect tile_mask) / box area."""
    H, W = tile_mask_px.shape
    covs = []
    for x1, y1, x2, y2 in boxes:
        xi1 = int(max(0, np.floor(x1))); yi1 = int(max(0, np.floor(y1)))
        xi2 = int(min(W, np.ceil(x2))); yi2 = int(min(H, np.ceil(y2)))
        area = (xi2 - xi1) * (yi2 - yi1)
        if area <= 0:
            continue
        covs.append(float(tile_mask_px[yi1:yi2, xi1:xi2].mean()))
    return np.array(covs, dtype=np.float32)


def tile_coverage(active_mask: np.ndarray, tile_px: int,
                  dilate_tiles: int) -> tuple[float, float]:
    """Return (raw tile active fraction, dilated tile active fraction)."""
    H, W = active_mask.shape
    Ht = (H + tile_px - 1) // tile_px
    Wt = (W + tile_px - 1) // tile_px
    # Pad up so reshape is clean
    pad_h = Ht * tile_px - H
    pad_w = Wt * tile_px - W
    if pad_h or pad_w:
        m = np.pad(active_mask.astype(np.uint8),
                   ((0, pad_h), (0, pad_w)), mode='constant')
    else:
        m = active_mask.astype(np.uint8)
    grid = m.reshape(Ht, tile_px, Wt, tile_px).max(axis=(1, 3))
    raw = float(grid.mean())
    if dilate_tiles > 0:
        k = 2 * dilate_tiles + 1
        kernel = np.ones((k, k), dtype=np.uint8)
        dil = cv2.dilate(grid.astype(np.uint8), kernel, iterations=1)
    else:
        dil = grid
    return raw, float(dil.mean())


def union_box_area_frac(active_mask: np.ndarray) -> float:
    """Fraction of frame covered by the tight axis-aligned union bbox."""
    if not active_mask.any():
        return 0.0
    ys, xs = np.where(active_mask)
    H, W = active_mask.shape
    return ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)) / (H * W)


def run_sequence(seq: str, tile_px: int, dilate_tiles: int,
                 warmup: int, max_frames: int | None,
                 containment_dilations: list[int] | None = None,
                 containment_thresh: float = 0.95) -> dict:
    imgs = sorted((KITTI_IMG_DIR / seq).glob('*.png'))
    if max_frames:
        imgs = imgs[:max_frames]
    gt_df = parse_kitti_labels(seq)
    rc = RetinaCore.golden_baseline()
    pixel_frac, tile_raw, tile_dil, box_frac = [], [], [], []
    # Per-dilation coverage samples over all GT boxes across all frames.
    dils = containment_dilations if containment_dilations else []
    coverage_by_dil: dict[int, list[float]] = {d: [] for d in dils}
    active_by_dil: dict[int, list[float]] = {d: [] for d in dils}
    for i, fp in enumerate(imgs):
        img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        out = rc.process_frame(img)
        if i < warmup:
            continue
        am = out['active_mask']
        pixel_frac.append(float(am.mean()))
        tr, td = tile_coverage(am, tile_px, dilate_tiles)
        tile_raw.append(tr); tile_dil.append(td)
        box_frac.append(union_box_area_frac(am))
        # Per-dilation tile-mask stats + GT containment.
        if dils:
            fg = gt_df[gt_df['frame'] == i] if not gt_df.empty else None
            gt_boxes = (fg[['x1', 'y1', 'x2', 'y2']].values
                        if fg is not None and not fg.empty else None)
            for d in dils:
                tm = tile_mask_from_active(am, tile_px, d)
                active_by_dil[d].append(float(tm.mean()))
                if gt_boxes is not None:
                    coverage_by_dil[d].extend(gt_coverage(tm, gt_boxes).tolist())

    row = {
        'sequence': seq,
        'n_frames_measured': len(pixel_frac),
        'mean_pixel_active_frac': float(np.mean(pixel_frac)) if pixel_frac else float('nan'),
        'mean_tile_raw_active_frac': float(np.mean(tile_raw)) if tile_raw else float('nan'),
        'mean_tile_dil_active_frac': float(np.mean(tile_dil)) if tile_dil else float('nan'),
        'mean_box_active_frac': float(np.mean(box_frac)) if box_frac else float('nan'),
        'median_pixel_active_frac': float(np.median(pixel_frac)) if pixel_frac else float('nan'),
        'median_tile_raw_active_frac': float(np.median(tile_raw)) if tile_raw else float('nan'),
        'median_tile_dil_active_frac': float(np.median(tile_dil)) if tile_dil else float('nan'),
        'median_box_active_frac': float(np.median(box_frac)) if box_frac else float('nan'),
    }
    for d in dils:
        covs = np.asarray(coverage_by_dil[d], dtype=np.float32)
        act = np.asarray(active_by_dil[d], dtype=np.float32)
        row[f'active_frac_dil{d}'] = float(act.mean()) if act.size else float('nan')
        if covs.size:
            row[f'gt_n_dil{d}'] = int(covs.size)
            row[f'gt_mean_cov_dil{d}'] = float(covs.mean())
            row[f'gt_median_cov_dil{d}'] = float(np.median(covs))
            row[f'gt_recall_dil{d}'] = float((covs >= containment_thresh).mean())
        else:
            row[f'gt_n_dil{d}'] = 0
            row[f'gt_mean_cov_dil{d}'] = float('nan')
            row[f'gt_median_cov_dil{d}'] = float('nan')
            row[f'gt_recall_dil{d}'] = float('nan')
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tile-px', type=int, default=16)
    ap.add_argument('--dilate-tiles', type=int, default=1)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--max-frames', type=int, default=None)
    ap.add_argument('--containment-thresh', type=float, default=0.95,
                    help='GT-box coverage threshold to count as contained.')
    ap.add_argument('--containment-dilations', type=int, nargs='+',
                    default=[0, 1, 2],
                    help='Dilations to sweep for GT tile-containment.')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    seqs = [f'{i:04d}' for i in range(7, 21)]
    print(f'Tile size: {args.tile_px}px, dilation: {args.dilate_tiles} tile(s), '
          f'warmup: {args.warmup} frames')
    print(f'Containment: threshold {args.containment_thresh:.0%}, '
          f'dilations {args.containment_dilations}')

    rows = []
    for i, seq in enumerate(seqs):
        r = run_sequence(seq, args.tile_px, args.dilate_tiles,
                         args.warmup, args.max_frames,
                         containment_dilations=args.containment_dilations,
                         containment_thresh=args.containment_thresh)
        rows.append(r)
        dil_recall_str = '  '.join(
            f'd{d}={r.get(f"gt_recall_dil{d}", float("nan")):.3f}'
            for d in args.containment_dilations)
        print(f'  [{i+1:>2d}/14] {seq}  '
              f'pixel={r["mean_pixel_active_frac"]*100:6.3f}%  '
              f'tile_dil={r["mean_tile_dil_active_frac"]*100:6.2f}%  '
              f'box={r["mean_box_active_frac"]*100:6.2f}%  '
              f'{dil_recall_str}')

    df = pd.DataFrame(rows)
    print('\n=== Aggregate (mean across 14 sequences) ===')
    for level in ['pixel', 'tile_raw', 'tile_dil', 'box']:
        col = f'mean_{level}_active_frac'
        active = df[col].mean() * 100
        sparse = 100 - active
        print(f'  {level:<10s} active = {active:6.3f}%   sparse = {sparse:6.3f}%')

    # Ratios telling the translation-gap story
    print('\n=== Sparsity translation gap ===')
    pix = df['mean_pixel_active_frac'].mean()
    tile_d = df['mean_tile_dil_active_frac'].mean()
    box = df['mean_box_active_frac'].mean()
    print(f'  Pixel -> Tile (dilated):    {tile_d / pix:6.1f}x expansion')
    print(f'  Tile  -> Union box:         {box / tile_d:6.1f}x expansion')
    print(f'  Pixel -> Union box:         {box / pix:6.1f}x expansion')

    # Containment-vs-cost curve for the sweep of dilations
    print('\n=== GT tile-containment sweep '
          f'(threshold = {args.containment_thresh:.0%} coverage) ===')
    print(f'  {"dil":>4s}  {"gt_boxes":>10s}  {"mean_cov":>10s}  '
          f'{"median_cov":>12s}  {"recall":>8s}  {"active_%":>10s}')
    for d in args.containment_dilations:
        n = df[f'gt_n_dil{d}'].sum()
        mean_cov = float(np.nansum(
            df[f'gt_mean_cov_dil{d}'] * df[f'gt_n_dil{d}']) / max(1, n))
        med_cov = float(df[f'gt_median_cov_dil{d}'].median())
        recall_agg = float(np.nansum(
            df[f'gt_recall_dil{d}'] * df[f'gt_n_dil{d}']) / max(1, n))
        active_pct = float(df[f'active_frac_dil{d}'].mean()) * 100
        print(f'  {d:>4d}  {int(n):>10d}  {mean_cov:>9.3f}%  '
              f'{med_cov:>11.3f}%  {recall_agg:>7.3f}   {active_pct:>9.2f}%')

    stamp = RetinaCore.golden_baseline().stamp()
    prov = {**stamp, 'git': git_hash(REPO), 'tile_px': args.tile_px,
            'dilate_tiles': args.dilate_tiles, 'warmup': args.warmup}
    out = Path(args.out) if args.out else (
        REPO / 'results' / '07_Neuro' / 'table_tile_compute_map.csv'
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f:
        f.write('# ' + ', '.join(f'{k}={v}' for k, v in prov.items()) + '\n')
    df.to_csv(out, mode='a', index=False)
    print(f'\nWrote {out}')


if __name__ == '__main__':
    main()
