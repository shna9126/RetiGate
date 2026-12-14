"""E-B: controlled synthetic parallax sweep.

Produces the operating boundary on demand. Controls object motion, texture,
and object size while varying only the depth-spread of the background.

Composite frame construction:
  Two Perlin-like fractal-noise texture "planes":
    - "far" plane shifts by DX_FAR px per frame (camera translation projected
      onto a far scene plane).
    - "near" plane shifts by DX_NEAR px per frame (same camera translation
      projected onto a nearer plane; DX_NEAR > DX_FAR).
  A spatial "near-fraction" mask (random rectangles totalling `near_fraction`
  of the frame) picks which pixels are drawn from near vs far.

  Foreground: a textured disk translating horizontally with an independent,
  fixed trajectory. Held constant across all sweep points so foreground
  motion cannot explain any changes.

Sweep: depth_spread = DX_NEAR - DX_FAR (px per frame), with all other
       parameters held fixed.

Per sweep point:
  1. Generate the frame sequence.
  2. Measure parallax_index with the same ORB+RANSAC pipeline used on real data.
  3. Run RetinaCore and measure mean ROI area (%).

Pre-registered success:
  A monotone transition in ROI area vs measured parallax;
  the parallax at which the sweep crosses ROI area = 60%
  falls within +-0.1 px of the observational boundary 0.30 px.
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


def make_fractal_texture(H: int, W: int, seed: int = 0,
                         octaves: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tex = np.zeros((H, W), dtype=np.float32)
    amp = 1.0
    for o in range(octaves):
        scale = 2 ** o
        h, w = max(2, H // scale), max(2, W // scale)
        noise = rng.random((h, w), dtype=np.float32) * 2.0 - 1.0
        up = cv2.resize(noise, (W, H), interpolation=cv2.INTER_LINEAR)
        tex += amp * up
        amp *= 0.5
    tex = (tex - tex.min()) / (tex.max() - tex.min() + 1e-9)
    return (tex * 255).astype(np.uint8)


def make_near_mask(H: int, W: int, near_fraction: float,
                   seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mask = np.zeros((H, W), dtype=bool)
    target = int(near_fraction * H * W)
    covered = 0
    tries = 0
    while covered < target and tries < 500:
        rh = int(rng.integers(H // 12, H // 4))
        rw = int(rng.integers(W // 12, W // 4))
        y = int(rng.integers(0, max(1, H - rh)))
        x = int(rng.integers(0, max(1, W - rw)))
        if not mask[y:y + rh, x:x + rw].all():
            new = np.zeros_like(mask)
            new[y:y + rh, x:x + rw] = True
            fresh = new & ~mask
            covered += int(fresh.sum())
            mask |= new
        tries += 1
    return mask


def make_fg_disk(H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    r = min(H, W) // 12
    disk = np.zeros((2 * r + 2, 2 * r + 2), dtype=np.uint8)
    yy, xx = np.ogrid[:disk.shape[0], :disk.shape[1]]
    cy, cx = disk.shape[0] // 2, disk.shape[1] // 2
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    rng = np.random.default_rng(7)
    tex = (rng.random(disk.shape) * 255).astype(np.uint8)
    disk[mask] = tex[mask]
    return disk, mask


def compose_frame(tex_far, tex_near, near_mask, phase_far, phase_near,
                  H, W, fg_disk, fg_mask, fg_x, fg_y) -> np.ndarray:
    Wt = tex_far.shape[1]
    xs = (np.arange(W) + phase_far) % Wt
    far = tex_far[:H, xs]
    xs = (np.arange(W) + phase_near) % Wt
    near = tex_near[:H, xs]
    frame = np.where(near_mask, near, far).astype(np.uint8)
    dh, dw = fg_disk.shape
    y1, x1 = min(H, fg_y + dh), min(W, fg_x + dw)
    y0, x0 = max(0, fg_y), max(0, fg_x)
    if y1 > y0 and x1 > x0:
        yy0 = max(0, -fg_y); xx0 = max(0, -fg_x)
        h = y1 - y0; w = x1 - x0
        sub_fg = fg_disk[yy0:yy0 + h, xx0:xx0 + w]
        sub_m = fg_mask[yy0:yy0 + h, xx0:xx0 + w]
        region = frame[y0:y1, x0:x1]
        region[sub_m] = sub_fg[sub_m]
        frame[y0:y1, x0:x1] = region
    return frame


def measure_parallax(frames: list[np.ndarray]) -> float:
    orb = cv2.ORB_create(nfeatures=1000, fastThreshold=10)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    resids = []
    for a, b in zip(frames[:-1], frames[1:]):
        kp1, d1 = orb.detectAndCompute(a, None)
        kp2, d2 = orb.detectAndCompute(b, None)
        if d1 is None or d2 is None or len(kp1) < 8 or len(kp2) < 8:
            continue
        matches = bf.match(d1, d2)
        if len(matches) < 8:
            continue
        src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        H, _ = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            continue
        warped = cv2.perspectiveTransform(src, H)
        resids.append(float(np.median(np.linalg.norm(warped - dst, axis=2))))
    return float(np.median(resids)) if resids else float('nan')


def _tile_dilated_frac(active_mask: np.ndarray, tile_px: int = 16,
                       dilate_tiles: int = 1) -> float:
    H, W = active_mask.shape
    Ht = (H + tile_px - 1) // tile_px
    Wt = (W + tile_px - 1) // tile_px
    m = active_mask.astype(np.uint8)
    pad_h = Ht * tile_px - H; pad_w = Wt * tile_px - W
    if pad_h or pad_w:
        m = np.pad(m, ((0, pad_h), (0, pad_w)), mode='constant')
    grid = m.reshape(Ht, tile_px, Wt, tile_px).max(axis=(1, 3))
    if dilate_tiles > 0:
        k = 2 * dilate_tiles + 1
        grid = cv2.dilate(grid.astype(np.uint8), np.ones((k, k), np.uint8))
    return float(grid.mean())


def run_one(depth_spread: float, near_fraction: float, fg_speed_px: float,
            n_frames: int, H: int, W: int, seed: int, warmup: int,
            dx_far: float = 3.0) -> dict:
    tex_far = make_fractal_texture(H, W * 2, seed=seed)
    tex_near = make_fractal_texture(H, W * 2, seed=seed + 1)
    near_mask = make_near_mask(H, W, near_fraction, seed=seed + 2)
    fg_disk, fg_mask = make_fg_disk(H, W)

    dx_near = dx_far + depth_spread
    fg_x0 = W // 4
    fg_y = H // 2 - fg_disk.shape[0] // 2

    frames = []
    for i in range(n_frames):
        phase_far = int(round(i * dx_far))
        phase_near = int(round(i * dx_near))
        fg_x = fg_x0 + int(round(i * fg_speed_px)) % (W - fg_disk.shape[1])
        frames.append(compose_frame(tex_far, tex_near, near_mask,
                                    phase_far, phase_near, H, W,
                                    fg_disk, fg_mask, fg_x, fg_y))

    parallax = measure_parallax(frames)

    rc = RetinaCore.golden_baseline()
    areas, pixel_active, tile_dil = [], [], []
    for i, f in enumerate(frames):
        out = rc.process_frame(f)
        if i < warmup:
            continue
        roi = rc.get_roi_bbox(out, frame_shape=(H, W, 1))
        if roi is None:
            areas.append(100.0)
        else:
            areas.append((roi[2] - roi[0]) * (roi[3] - roi[1]) / (H * W) * 100.0)
        pixel_active.append(float(out['active_mask'].mean()))
        tile_dil.append(_tile_dilated_frac(out['active_mask']))

    return {
        'depth_spread_px': depth_spread,
        'near_fraction': near_fraction,
        'fg_speed_px': fg_speed_px,
        'dx_far_px': dx_far,
        'measured_parallax_px': parallax,
        'mean_roi_area_pct': float(np.mean(areas)),
        'mean_pixel_active_pct': float(np.mean(pixel_active)) * 100,
        'mean_tile_dil_pct': float(np.mean(tile_dil)) * 100,
        'n_frames_measured': len(areas),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--H', type=int, default=375)
    ap.add_argument('--W', type=int, default=1242)
    ap.add_argument('--n-frames', type=int, default=60)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--near-fraction', type=float, default=0.5)
    ap.add_argument('--fg-speed-px', type=float, default=2.0)
    ap.add_argument('--dx-far', type=float, default=3.0)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    grid = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0]

    print(f'H={args.H} W={args.W} n_frames={args.n_frames} '
          f'near_frac={args.near_fraction} fg_speed={args.fg_speed_px} '
          f'dx_far={args.dx_far}')
    print(f'{"depth_spread":>13s}  {"parallax":>10s}  {"pix":>7s}  '
          f'{"tile_dil":>9s}  {"box":>7s}')
    rows = []
    for d in grid:
        r = run_one(d, args.near_fraction, args.fg_speed_px,
                    args.n_frames, args.H, args.W, args.seed, args.warmup,
                    dx_far=args.dx_far)
        rows.append(r)
        print(f'  {d:>11.2f} px  {r["measured_parallax_px"]:>8.3f}px  '
              f'{r["mean_pixel_active_pct"]:>6.3f}%  '
              f'{r["mean_tile_dil_pct"]:>7.2f}%  '
              f'{r["mean_roi_area_pct"]:>6.2f}%')

    df = pd.DataFrame(rows)
    df_sorted = df.sort_values('measured_parallax_px').reset_index(drop=True)

    # Report the parallax at which each representation crosses a saturation
    # threshold. Use different thresholds appropriate to each level.
    thresholds = {
        'mean_pixel_active_pct': 1.0,   # 1% pixels active
        'mean_tile_dil_pct': 30.0,      # 30% tiles active (near KITTI mean)
        'mean_roi_area_pct': 60.0,      # matches observational boundary
    }
    print('\n=== Sweep boundary per representation ===')
    for col, thr in thresholds.items():
        below = df_sorted[df_sorted[col] < thr]
        above = df_sorted[df_sorted[col] >= thr]
        if len(below) and len(above):
            px_below = below['measured_parallax_px'].max()
            px_above = above['measured_parallax_px'].min()
            boundary = 0.5 * (px_below + px_above)
            print(f'  {col:<24s} threshold={thr:>5.1f}  '
                  f'boundary~{boundary:>5.2f}px  '
                  f'[bracket {px_below:.2f}..{px_above:.2f}]')
        elif len(below) == 0:
            print(f'  {col:<24s} threshold={thr:>5.1f}  '
                  f'ALWAYS ABOVE at every sweep point')
        else:
            print(f'  {col:<24s} threshold={thr:>5.1f}  '
                  f'NEVER CROSSED in this sweep')

    stamp = RetinaCore.golden_baseline().stamp()
    prov = {**stamp, 'git': git_hash(REPO), 'H': args.H, 'W': args.W,
            'n_frames': args.n_frames, 'warmup': args.warmup,
            'near_fraction': args.near_fraction,
            'fg_speed_px': args.fg_speed_px, 'dx_far': args.dx_far,
            'seed': args.seed}
    out = Path(args.out) if args.out else (
        REPO / 'results' / '07_Neuro' / 'table_synthetic_parallax.csv'
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w') as f:
        f.write('# ' + ', '.join(f'{k}={v}' for k, v in prov.items()) + '\n')
    df.to_csv(out, mode='a', index=False)
    print(f'Wrote {out}')

    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, col, label in zip(
            axes,
            ['mean_pixel_active_pct', 'mean_tile_dil_pct',
             'mean_roi_area_pct'],
            ['Pixel active (%)', 'Tile-dilated active (%)',
             'Union ROI area (%)']):
            ax.plot(df_sorted['measured_parallax_px'], df_sorted[col],
                    'o-', color='#c0392b', linewidth=2, markersize=6)
            ax.axvline(0.30, color='#2980b9', linestyle='--',
                       linewidth=1, alpha=0.6,
                       label='observational boundary (0.30 px)')
            ax.set_xlabel('Measured parallax (px)')
            ax.set_ylabel(label)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        plt.suptitle(
            f'Controlled synthetic parallax sweep '
            f'(dx_far={args.dx_far}, fg_speed={args.fg_speed_px})',
            y=1.03)
        plt.tight_layout()
        out_fig = REPO / 'figures' / 'fig_synthetic_parallax.png'
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_fig, dpi=150, bbox_inches='tight')
        print(f'Wrote {out_fig}')
    except Exception as e:
        print(f'plot skipped: {e}')


if __name__ == '__main__':
    main()
