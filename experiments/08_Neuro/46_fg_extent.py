"""Foreground-extent axis for the parallax operating envelope.

For each sequence, compute mean per-frame fraction of image area covered by
ground-truth foreground:
  - KITTI: union of GT bboxes (excluding DontCare) / image area
  - MOT17: union of GT bboxes (flag==1, cls==1) / image area
  - DAVIS: fraction of nonzero pixels in per-frame instance mask
  - Middlebury: no GT -> NaN

Frames are sampled evenly to bound cost. Boxes are unioned via a mask
rasterization step so overlapping boxes are counted once.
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

KITTI_LABEL_DIR = REPO / "data" / "kitti" / "data_tracking_image" / "label_02"
KITTI_IMG_DIR = REPO / "data" / "kitti" / "data_tracking_image" / "image_02"
MOT17_DIR = REPO / "data" / "mot17" / "MOT17" / "train"
DAVIS_ANN = REPO / "data" / "davis" / "DAVIS" / "Annotations" / "480p"
DAVIS_IMG = REPO / "data" / "davis" / "DAVIS" / "JPEGImages" / "480p"


def _union_area_frac(boxes: list[tuple[float, float, float, float]],
                     W: int, H: int) -> float:
    if not boxes:
        return 0.0
    mask = np.zeros((H, W), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        xi1, yi1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
        xi2, yi2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
        if xi2 > xi1 and yi2 > yi1:
            mask[yi1:yi2, xi1:xi2] = 1
    return float(mask.mean())


def kitti_fg_extent(seq: str, sample_n: int = 100) -> tuple[float, int]:
    lf = KITTI_LABEL_DIR / f"{seq}.txt"
    imgs = sorted((KITTI_IMG_DIR / seq).glob("*.png"))
    if not lf.exists() or not imgs:
        return float("nan"), 0
    first = cv2.imread(str(imgs[0]))
    H, W = first.shape[:2]
    df = pd.read_csv(lf, sep=r"\s+", header=None, engine="python")
    df = df[[0, 2, 6, 7, 8, 9]]
    df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
    df = df[df["type"] != "DontCare"]
    frames_with_gt = sorted(df["frame"].unique())
    if not frames_with_gt:
        return 0.0, 0
    picks = np.linspace(0, len(frames_with_gt) - 1,
                        num=min(sample_n, len(frames_with_gt)), dtype=int)
    fracs = []
    for i in picks:
        f = frames_with_gt[i]
        boxes = df[df.frame == f][["x1", "y1", "x2", "y2"]].values.tolist()
        fracs.append(_union_area_frac(boxes, W, H))
    return float(np.mean(fracs)), len(picks)


def mot17_fg_extent(seq: str, sample_n: int = 100) -> tuple[float, int]:
    gt = MOT17_DIR / seq / "gt" / "gt.txt"
    imgs = sorted((MOT17_DIR / seq / "img1").glob("*.jpg"))
    if not gt.exists() or not imgs:
        return float("nan"), 0
    first = cv2.imread(str(imgs[0]))
    H, W = first.shape[:2]
    df = pd.read_csv(gt, header=None)
    df = df.iloc[:, :9]
    df.columns = ["frame", "id", "x", "y", "w", "h", "flag", "cls", "vis"]
    df = df[(df["flag"] == 1) & (df["cls"] == 1)].copy()
    df["x1"] = df["x"]; df["y1"] = df["y"]
    df["x2"] = df["x"] + df["w"]; df["y2"] = df["y"] + df["h"]
    frames_with_gt = sorted(df["frame"].unique())
    if not frames_with_gt:
        return 0.0, 0
    picks = np.linspace(0, len(frames_with_gt) - 1,
                        num=min(sample_n, len(frames_with_gt)), dtype=int)
    fracs = []
    for i in picks:
        f = frames_with_gt[i]
        boxes = df[df.frame == f][["x1", "y1", "x2", "y2"]].values.tolist()
        fracs.append(_union_area_frac(boxes, W, H))
    return float(np.mean(fracs)), len(picks)


def davis_fg_extent(seq: str, sample_n: int = 30) -> tuple[float, int]:
    ann_dir = DAVIS_ANN / seq
    masks = sorted(ann_dir.glob("*.png"))
    if not masks:
        return float("nan"), 0
    picks = np.linspace(0, len(masks) - 1,
                        num=min(sample_n, len(masks)), dtype=int)
    fracs = []
    for i in picks:
        m = cv2.imread(str(masks[i]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        fracs.append(float((m > 0).mean()))
    return float(np.mean(fracs)) if fracs else float("nan"), len(fracs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results" / "07_Neuro" /
                                          "table_fg_extent.csv"))
    args = ap.parse_args()

    rows = []

    # KITTI test split 0007..0020
    for i in range(7, 21):
        seq = f"{i:04d}"
        fg, n = kitti_fg_extent(seq)
        rows.append({"dataset": "kitti", "sequence": seq,
                     "fg_extent": fg, "n_frames_sampled": n})
        print(f"  kitti {seq}  fg={fg:.4f}  n={n}")

    # MOT17
    if MOT17_DIR.exists():
        for d in sorted(MOT17_DIR.iterdir()):
            if not d.is_dir():
                continue
            fg, n = mot17_fg_extent(d.name)
            rows.append({"dataset": "mot17", "sequence": d.name,
                         "fg_extent": fg, "n_frames_sampled": n})
            print(f"  mot17 {d.name}  fg={fg:.4f}  n={n}")

    # DAVIS (all sequences with annotations)
    if DAVIS_ANN.exists():
        for d in sorted(DAVIS_ANN.iterdir()):
            if not d.is_dir():
                continue
            fg, n = davis_fg_extent(d.name)
            rows.append({"dataset": "davis", "sequence": d.name,
                         "fg_extent": fg, "n_frames_sampled": n})
    print(f"  davis: {sum(1 for r in rows if r['dataset']=='davis')} sequences")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nWrote {out}")
    print(df.groupby("dataset")["fg_extent"].describe())


if __name__ == "__main__":
    main()
