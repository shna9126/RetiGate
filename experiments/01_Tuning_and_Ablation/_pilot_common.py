"""Shared pilot harness for E1–E4 (scripts 42–45).

Two datasets:

  * kitti: 3-sequence failure-mode pilot (0006 moderate/working,
    0012 stationary/low-retention, 0019 dispersed foci/saturated), 100
    frames each. GT = KITTI tracking labels (Car/Van/Truck/Tram +
    Pedestrian/Person_sitting + Cyclist), DontCare excluded.
  * davis: original 8-sequence subset used by earlier passes.

Same ROI-union extractor, IoG containment metric, and area-% helper.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pandas as pd


IOG_THRESHOLD = 0.5

# ── KITTI ────────────────────────────────────────────────────
KITTI_ROOT = Path("data/kitti/data_tracking_image")
KITTI_IMG_DIR = KITTI_ROOT / "image_02"
KITTI_LBL_DIR = KITTI_ROOT / "label_02"

KITTI_PILOT_SEQUENCES = ["0006", "0012", "0019"]
KITTI_PILOT_MAX_FRAMES = 100

KITTI_EVAL_CLASSES = {
    "Car", "Van", "Truck", "Tram",
    "Pedestrian", "Person_sitting",
    "Cyclist",
}

# ── DAVIS ────────────────────────────────────────────────────
DAVIS_ROOT = Path("data/davis/DAVIS")
DAVIS_IMG_DIR = DAVIS_ROOT / "JPEGImages" / "480p"
DAVIS_ANNOT_DIR = DAVIS_ROOT / "Annotations" / "480p"

DAVIS_PILOT_SEQUENCES = [
    "car-roundabout", "breakdance", "dog", "camel", "bmx-trees",
    "kite-surf", "libby", "motocross-jump",
]
DAVIS_PILOT_MAX_FRAMES = 0  # no cap


# ── GT loaders ───────────────────────────────────────────────
def load_kitti_gt(seq: str) -> dict[int, list[list[int]]]:
    """Return {frame_idx: [[x1,y1,x2,y2], ...]} for evaluated classes."""
    label_path = KITTI_LBL_DIR / f"{seq}.txt"
    try:
        df = pd.read_csv(label_path, sep=" ", header=None)
    except Exception:
        return {}
    df = df[[0, 2, 6, 7, 8, 9]]
    df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
    df = df[df["type"].isin(KITTI_EVAL_CLASSES)]
    out: dict[int, list[list[int]]] = {}
    for f, sub in df.groupby("frame"):
        out[int(f)] = [
            [int(r.x1), int(r.y1), int(r.x2), int(r.y2)]
            for r in sub.itertuples(index=False)
        ]
    return out


def load_davis_gt_for_frame(seq: str, img_path: Path) -> list[list[int]]:
    mask_p = DAVIS_ANNOT_DIR / seq / img_path.name.replace(".jpg", ".png")
    if not mask_p.exists():
        return []
    mask = cv2.imread(str(mask_p), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    boxes = []
    for uid in np.unique(mask):
        if uid == 0:
            continue
        ys, xs = np.where(mask == uid)
        if xs.size == 0:
            continue
        boxes.append([int(xs.min()), int(ys.min()),
                      int(xs.max()), int(ys.max())])
    return boxes


# ── Frame iterator ───────────────────────────────────────────
def pilot_defaults(dataset: str):
    if dataset == "kitti":
        return KITTI_PILOT_SEQUENCES, KITTI_PILOT_MAX_FRAMES
    if dataset == "davis":
        return DAVIS_PILOT_SEQUENCES, DAVIS_PILOT_MAX_FRAMES
    raise ValueError(f"Unknown dataset: {dataset}")


def sequence_frame_paths(dataset: str, seq: str) -> list[Path]:
    if dataset == "kitti":
        return sorted((KITTI_IMG_DIR / seq).glob("*.png"))
    if dataset == "davis":
        return sorted((DAVIS_IMG_DIR / seq).glob("*.jpg"))
    raise ValueError(dataset)


def load_frame(img_path: Path) -> np.ndarray | None:
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    return img


def gt_for_frame(dataset: str, seq: str, frame_idx: int,
                 img_path: Path,
                 kitti_gt_cache: dict | None = None) -> list[list[int]]:
    if dataset == "kitti":
        assert kitti_gt_cache is not None
        return kitti_gt_cache.get(frame_idx, [])
    return load_davis_gt_for_frame(seq, img_path)


# ── ROI extraction (matches RetinaCore.get_roi_bbox semantics) ─
def roi_union_from_mask(processed: np.ndarray, frame_shape: tuple,
                        pad: int, max_area_frac: float,
                        post_min_component_px: int):
    H, W = frame_shape[:2]
    cnts, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    lim = max_area_frac * H * W
    accepted, oversized = [], []
    for c in cnts:
        a = float(cv2.contourArea(c))
        if a <= post_min_component_px:
            continue
        rect = cv2.boundingRect(c)
        if a <= lim:
            accepted.append(rect)
        else:
            oversized.append((a, rect))
    if not accepted:
        if not oversized:
            return None
        oversized.sort(key=lambda x: x[0])
        accepted = [oversized[0][1]]
    xs1, ys1, xs2, ys2 = [], [], [], []
    for (x, y, bw, bh) in accepted:
        xs1.append(x); ys1.append(y)
        xs2.append(x + bw); ys2.append(y + bh)
    x1 = max(0, min(xs1) - pad); y1 = max(0, min(ys1) - pad)
    x2 = min(W, max(xs2) + pad); y2 = min(H, max(ys2) + pad)
    return (x1, y1, x2, y2)


def iog_covered(gt_box, roi, thr: float = IOG_THRESHOLD) -> bool:
    if roi is None:
        return False
    ix1 = max(gt_box[0], roi[0]); iy1 = max(gt_box[1], roi[1])
    ix2 = min(gt_box[2], roi[2]); iy2 = min(gt_box[3], roi[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    gt_area = (gt_box[2] - gt_box[0]) * (gt_box[3] - gt_box[1])
    if gt_area <= 0:
        return False
    return (inter / gt_area) >= thr


def area_pct(box, w: int, h: int) -> float:
    if box is None:
        return 0.0
    return (box[2] - box[0]) * (box[3] - box[1]) / float(w * h) * 100.0


# ── Sequence-level driver ────────────────────────────────────
def iter_pilot(dataset: str, sequences: list[str],
               max_frames_per_seq: int) -> Iterator[tuple]:
    """Yield (seq, frame_idx, img_bgr, gt_boxes) tuples.

    frame_idx is the KITTI frame number when dataset=='kitti', or the
    positional index within the sequence otherwise.
    """
    for seq in sequences:
        paths = sequence_frame_paths(dataset, seq)
        if max_frames_per_seq > 0:
            paths = paths[:max_frames_per_seq]
        kitti_gt = load_kitti_gt(seq) if dataset == "kitti" else None
        for i, p in enumerate(paths):
            img = load_frame(p)
            if img is None:
                continue
            frame_idx = int(p.stem) if dataset == "kitti" else i
            gt = gt_for_frame(dataset, seq, frame_idx, p, kitti_gt)
            yield seq, frame_idx, img, gt
