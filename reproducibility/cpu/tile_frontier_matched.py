#!/usr/bin/env python3
"""Matched-protocol union-box vs tile-grid containment-area frontier (NEW analysis code), resumable.

55_tile_granularity_pareto.py plots tile curves against a HARD-CODED union-box point
(BOX_RECALL=96.21, BOX_ACTIVE=71.356); the manuscript table says 96.14 / 71.83. This script
measures every representation on the same frames, same GT and same coverage rule in one pass:
  * box      : shipped ROI, RetinaCore.get_roi_bbox (dilate 35, area filter, pad 40, margin 10%)
  * box_raw  : bounding box of all active pixels, no dilation/padding (51's union_box_area_frac)
  * tileT_dD : tile grid T in {8,16,32} px, Chebyshev dilation D tiles (as in 51)
Coverage of a GT box = fraction of its area inside the representation mask; recall@0.95 = share
of GT with coverage >= 0.95 (51's rule). The shipped box is also scored with the manuscript's
5-px full-containment rule. Frames: KITTI test 0007-0020, warmup 5, 7 mapped classes (as in 51).
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="."); ap.add_argument("--kitti", default="data/kitti/data_tracking_image")
ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--max-frames", type=int, default=0)
ap.add_argument("--tiles", type=int, nargs="+", default=[8, 16, 32])
ap.add_argument("--dils", type=int, nargs="+", default=[0, 1, 2, 3, 4, 6, 8, 12])
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.repo).resolve())); from retigate import RetinaCore
CLS = ["Car", "Van", "Truck", "Tram", "Pedestrian", "Person_sitting", "Cyclist"]
img_dir, lbl_dir = Path(a.kitti) / "image_02", Path(a.kitti) / "label_02"
seqs = sorted(d.name for d in img_dir.iterdir() if d.is_dir())[7:]
ck = Path(a.ckpt); ck.mkdir(parents=True, exist_ok=True)
reps = ["box", "box_raw"] + [f"tile{t}_d{d}" for t in a.tiles for d in a.dils]

def tile_mask(am, t, d):
    H, W = am.shape; gh, gw = -(-H // t), -(-W // t)
    pad = np.zeros((gh * t, gw * t), np.uint8); pad[:H, :W] = am
    g = pad.reshape(gh, t, gw, t).max(axis=(1, 3))
    if d > 0: g = cv2.dilate(g, np.ones((2 * d + 1, 2 * d + 1), np.uint8))
    return np.kron(g, np.ones((t, t), np.uint8))[:H, :W]

def coverage(mask, boxes):
    ii = cv2.integral(mask.astype(np.uint8)); H, W = mask.shape; out = []
    for x1, y1, x2, y2 in boxes:
        x1, y1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
        x2, y2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
        A = max(0, x2 - x1) * max(0, y2 - y1)
        out.append(0.0 if A == 0 else (ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1]) / A)
    return out

for seq in seqs:
    f = ck / f"{seq}.npz"
    if f.exists(): print(seq, "checkpoint", flush=True); continue
    gt = pd.read_csv(lbl_dir / f"{seq}.txt", sep=" ", header=None); gt = gt[gt[2].isin(CLS)]
    rc = RetinaCore.golden_baseline()
    paths = sorted((img_dir / seq).glob("*.png"))
    if a.max_frames: paths = paths[:a.max_frames]
    cov = {r: [] for r in reps}; area = {r: [] for r in reps}; contain = []
    for i, p in enumerate(paths):
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE); H, W = img.shape
        out = rc.process_frame(img); roi = rc.get_roi_bbox(out, frame_shape=(H, W, 3))
        if i < a.warmup: continue
        fg = gt[gt[0] == i]; boxes = fg[[6, 7, 8, 9]].values if len(fg) else []
        am = out["active_mask"].astype(np.uint8)
        bm = np.zeros((H, W), np.uint8)
        if roi is not None: bm[roi[1]:roi[3], roi[0]:roi[2]] = 1
        rm = np.zeros((H, W), np.uint8); ys, xs = np.nonzero(am)
        if ys.size: rm[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 1
        masks = {"box": bm, "box_raw": rm}
        for t in a.tiles:
            for d in a.dils: masks[f"tile{t}_d{d}"] = tile_mask(am, t, d)
        for r, mk in masks.items():
            area[r].append(float(mk.mean()))
            if len(boxes): cov[r].extend(coverage(mk, boxes))
        for b in boxes:
            contain.append(roi is not None and b[0] >= roi[0] - 5 and b[1] >= roi[1] - 5 and b[2] <= roi[2] + 5 and b[3] <= roi[3] + 5)
    tmp = ck / f".{seq}.tmp.npz"
    np.savez(tmp, contain=np.array(contain, bool), **{f"cov__{r}": np.array(cov[r], np.float32) for r in reps},
             **{f"area__{r}": np.array(area[r], np.float32) for r in reps})
    tmp.replace(f); print(seq, "done", flush=True)

C = {r: [] for r in reps}; A = {r: [] for r in reps}; K = []
for seq in seqs:
    z = np.load(ck / f"{seq}.npz"); K.append(z["contain"])
    for r in reps: C[r].append(z[f"cov__{r}"]); A[r].append(z[f"area__{r}"])
rows = []
for r in reps:
    c = np.concatenate(C[r]); ar = np.concatenate(A[r])
    rows.append(dict(representation=r, gt_boxes=c.size, recall_cov95_pct=100 * (c >= 0.95).mean(),
                     mean_coverage_pct=100 * c.mean(), mean_active_area_pct=100 * ar.mean(), frames=ar.size))
k = np.concatenate(K)
rows.append(dict(representation="box_5px_full_containment", gt_boxes=k.size, recall_cov95_pct=100 * k.mean(),
                 mean_coverage_pct=np.nan, mean_active_area_pct=rows[0]["mean_active_area_pct"], frames=rows[0]["frames"]))
df = pd.DataFrame(rows)
with open(a.out, "w") as fh:
    fh.write("# " + ", ".join(f"{k}={v}" for k, v in RetinaCore.golden_baseline().stamp().items())
             + f", warmup={a.warmup}, classes=7, rule=coverage>=0.95\n")
df.to_csv(a.out, mode="a", index=False); print(df.to_string(index=False))
