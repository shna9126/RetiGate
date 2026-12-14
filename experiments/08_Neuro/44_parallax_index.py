"""Parallax-index measurement across KITTI, MOT17, DAVIS, Middlebury.

Definition (per sequence):
  Sample K frame pairs (i, i+stride). For each pair:
    1. Detect ORB features in both frames.
    2. Match with BFMatcher(NORM_HAMMING, crossCheck=True).
    3. Fit a RANSAC homography (findHomography, cv2.RANSAC, threshold 5 px).
    4. Apply H to source correspondences.
    5. Record median L2 residual between warped src and dst over ALL matches.
  Parallax index = median of per-pair medians (px).

Rationale:
  Homography is the CV analogue of vestibulo-ocular reflex (gaze stabilization).
  Under static or pan camera, a single homography explains most of the motion
  field, so the residual is small. Under forward translation with depth
  variation (parallax), no single-plane homography can align all points
  simultaneously, so the residual grows. This is a scene-intrinsic property
  measured independently of our gate.

Usage:
  python 44_parallax_index.py --dataset kitti --out results/07_Neuro/parallax_kitti.csv
  python 44_parallax_index.py --dataset mot17 --out ...
  python 44_parallax_index.py --dataset davis --n-seqs 30 --out ...
  python 44_parallax_index.py --dataset middlebury --out ...
"""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from retigate import RetinaCore  # noqa: E402
from retigate.utils.provenance import git_hash  # noqa: E402


DATASET_ROOTS = {
    "kitti": REPO / "data" / "kitti" / "data_tracking_image" / "image_02",
    "mot17": REPO / "data" / "mot17" / "MOT17" / "train",
    "davis": REPO / "data" / "davis" / "DAVIS" / "JPEGImages" / "480p",
    "middlebury": REPO / "data" / "middlebury" / "other-data",
}
DATASET_IMG_GLOBS = {
    "kitti": "*.png",
    "mot17": "img1/*.jpg",
    "davis": "*.jpg",
    "middlebury": "*.png",
}


def list_sequences(dataset: str, kitti_split_test: bool = True) -> list[Path]:
    root = DATASET_ROOTS[dataset]
    if dataset == "kitti":
        seqs = sorted(d for d in root.iterdir() if d.is_dir())
        if kitti_split_test:
            seqs = seqs[7:]  # test split 0007..0020
        return seqs
    return sorted(d for d in root.iterdir() if d.is_dir())


def load_frames(seq_dir: Path, dataset: str) -> list[Path]:
    return sorted(seq_dir.glob(DATASET_IMG_GLOBS[dataset]))


def pair_residual(g1: np.ndarray, g2: np.ndarray, orb, bf,
                  ransac_thresh_px: float = 5.0
                  ) -> tuple[float | None, float, float, int, float]:
    """Decompose per-pair displacement into total / explained / residual (px).

    total     = median |dst - src|                       (raw flow)
    explained = median |H(src) - src|                    (camera model output)
    residual  = median |H(src) - dst|                    (parallax index)

    Returns (residual, explained, total, n_matches, inlier_frac). residual is
    None when a homography cannot be fitted.
    """
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None, float('nan'), float('nan'), 0, 0.0
    matches = bf.match(des1, des2)
    if len(matches) < 8:
        return None, float('nan'), float('nan'), len(matches), 0.0
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    total = float(np.median(np.linalg.norm(dst - src, axis=2).ravel()))
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_thresh_px)
    if H is None:
        return None, float('nan'), total, len(matches), 0.0
    warped = cv2.perspectiveTransform(src, H)
    residual = float(np.median(np.linalg.norm(warped - dst, axis=2).ravel()))
    explained = float(np.median(np.linalg.norm(warped - src, axis=2).ravel()))
    inlier_frac = float(mask.ravel().mean()) if mask is not None else float("nan")
    return residual, explained, total, len(matches), inlier_frac


def run_sequence(seq_dir: Path, dataset: str,
                 stride: int, n_pairs: int, warmup: int,
                 max_frames: int | None,
                 gate_stats: bool = True) -> dict:
    frames = load_frames(seq_dir, dataset)
    if max_frames is not None:
        frames = frames[:max_frames]
    empty = {"sequence": seq_dir.name, "n_frames": len(frames),
             "n_pairs_used": 0, "parallax_index_px": float("nan"),
             "parallax_p90_px": float("nan"),
             "explained_flow_px": float("nan"),
             "total_flow_px": float("nan"),
             "median_inlier_frac": float("nan"), "median_matches": 0,
             "mean_area_pct": float("nan"), "mean_sparsity": float("nan"),
             "n_gate_frames": 0}
    if len(frames) < stride + warmup + 2:
        return empty

    orb = cv2.ORB_create(nfeatures=1000, fastThreshold=10)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    lo, hi = warmup, len(frames) - stride - 1
    if hi <= lo:
        return empty
    idxs = np.linspace(lo, hi, num=min(n_pairs, hi - lo + 1), dtype=int)

    resids, explaineds, totals, inliers, match_counts = [], [], [], [], []
    for i in idxs:
        g1 = cv2.imread(str(frames[i]), cv2.IMREAD_GRAYSCALE)
        g2 = cv2.imread(str(frames[i + stride]), cv2.IMREAD_GRAYSCALE)
        if g1 is None or g2 is None:
            continue
        # Common resize target to keep results comparable across datasets.
        h, w = g1.shape[:2]
        long_side = max(h, w)
        if long_side > 960:
            s = 960.0 / long_side
            g1 = cv2.resize(g1, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            g2 = cv2.resize(g2, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        r, e, t, n, inl = pair_residual(g1, g2, orb, bf)
        if r is None:
            continue
        resids.append(r); explaineds.append(e); totals.append(t)
        inliers.append(inl); match_counts.append(n)

    # Gate stats on the same sequence (streaming through frames sequentially).
    area_pcts, sparsities, n_gate = [], [], 0
    if gate_stats and len(frames) >= warmup + 5:
        rc = RetinaCore.golden_baseline()
        for j, fp in enumerate(frames):
            g = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            h, w = g.shape[:2]
            long_side = max(h, w)
            if long_side > 960:
                s = 960.0 / long_side
                g = cv2.resize(g, (int(w * s), int(h * s)),
                               interpolation=cv2.INTER_AREA)
            out = rc.process_frame(g)
            if j < warmup:
                continue
            roi = rc.get_roi_bbox(out, frame_shape=(g.shape[0], g.shape[1], 1))
            H_, W_ = g.shape[:2]
            if roi is None:
                area = 100.0
            else:
                area = (roi[2] - roi[0]) * (roi[3] - roi[1]) / (W_ * H_) * 100.0
            area_pcts.append(area)
            sparsities.append(float(out["sparsity"]))
            n_gate += 1

    if not resids:
        return empty

    out_row = {
        "sequence": seq_dir.name,
        "n_frames": len(frames),
        "n_pairs_used": len(resids),
        "parallax_index_px": float(np.median(resids)),
        "parallax_p90_px": float(np.percentile(resids, 90)),
        "explained_flow_px": float(np.median(explaineds)),
        "total_flow_px": float(np.median(totals)),
        "median_inlier_frac": float(np.median(inliers)),
        "median_matches": int(np.median(match_counts)),
        "mean_area_pct": float(np.mean(area_pcts)) if area_pcts else float("nan"),
        "mean_sparsity": float(np.mean(sparsities)) if sparsities else float("nan"),
        "n_gate_frames": n_gate,
    }
    return out_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASET_ROOTS.keys()))
    ap.add_argument("--stride", type=int, default=1,
                    help="Frame stride for pair sampling.")
    ap.add_argument("--n-pairs", type=int, default=50,
                    help="Number of frame pairs per sequence (evenly spaced).")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=None,
                    help="Cap on frames per sequence (for speed).")
    ap.add_argument("--n-seqs", type=int, default=None,
                    help="Cap on number of sequences (evenly sampled).")
    ap.add_argument("--kitti-all", action="store_true",
                    help="Use ALL KITTI sequences 0000..0020 instead of test split.")
    ap.add_argument("--no-gate", action="store_true",
                    help="Skip gate stats (parallax only).")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seqs = list_sequences(args.dataset, kitti_split_test=not args.kitti_all)
    if args.n_seqs and args.n_seqs < len(seqs):
        picks = np.linspace(0, len(seqs) - 1, num=args.n_seqs, dtype=int)
        seqs = [seqs[i] for i in picks]
    print(f"Dataset={args.dataset} sequences={len(seqs)}")

    rows = []
    t0 = time.perf_counter()
    for i, seq in enumerate(seqs):
        r = run_sequence(seq, args.dataset, args.stride, args.n_pairs,
                         args.warmup, args.max_frames,
                         gate_stats=not args.no_gate)
        r["dataset"] = args.dataset
        rows.append(r)
        print(f"  [{i+1:>3d}/{len(seqs)}] {seq.name:<30s} "
              f"resid={r['parallax_index_px']:.2f}  "
              f"expl={r['explained_flow_px']:.2f}  "
              f"tot={r['total_flow_px']:.2f}  "
              f"area={r.get('mean_area_pct', float('nan')):.1f}%  "
              f"n={r['n_pairs_used']}")

    df = pd.DataFrame(rows)
    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.1f}s")
    print(df[["sequence", "parallax_index_px", "median_inlier_frac"]].describe())

    prov = {"git": git_hash(REPO), "dataset": args.dataset,
            "stride": args.stride, "n_pairs": args.n_pairs,
            "warmup": args.warmup, "max_frames": args.max_frames or "all",
            "ransac_thresh_px": 5.0, "long_side_px": 960,
            "orb_nfeatures": 1000, "orb_fastThreshold": 10}
    out = Path(args.out) if args.out else (
        REPO / "results" / "07_Neuro" / f"parallax_{args.dataset}.csv"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("# " + ", ".join(f"{k}={v}" for k, v in prov.items()) + "\n")
    df.to_csv(out, mode="a", index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
