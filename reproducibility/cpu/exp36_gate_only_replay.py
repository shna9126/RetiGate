#!/usr/bin/env python3
"""Gate-only replay of Experiment 36's active-frame accounting (no detector), resumable per sequence.

Mirrors experiments/03_Efficiency_Evaluations/36_dataset_efficiency.py: fresh golden_baseline
per sequence, every frame processed, ROI = get_roi_bbox(frame_shape=img.shape), active iff
ROI is not None and area < 0.95*W*H, frames i < warmup (10) not counted. Also counts <99%
and <100% so the threshold question is answered from the same pass.
"""
import argparse, sys
from pathlib import Path
import cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import _ckpt
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="."); ap.add_argument("--kitti", default="data/kitti/data_tracking_image")
ap.add_argument("--historical", required=True); ap.add_argument("--warmup", type=int, default=10)
ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.repo).resolve())); from retigate import RetinaCore
img_dir = Path(a.kitti) / "image_02"
seqs = sorted(d.name for d in img_dir.iterdir() if d.is_dir())[7:]
rows = []
for seq in seqs:
    if _ckpt.done(a.ckpt, seq):
        rows.append(_ckpt.load(a.ckpt, seq)); print(seq, "checkpoint", flush=True); continue
    rc = RetinaCore.golden_baseline(); rc.threshold = 0.10
    n = c95 = c99 = c100 = 0
    for i, p in enumerate(sorted((img_dir / seq).glob("*.png"))):
        img = cv2.imread(str(p)); H, W = img.shape[:2]
        out = rc.process_frame(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        roi = rc.get_roi_bbox(out, frame_shape=img.shape)
        if i < a.warmup: continue
        ar = None if roi is None else (roi[2] - roi[0]) * (roi[3] - roi[1])
        n += 1; c95 += int(ar is not None and ar < 0.95 * W * H)
        c99 += int(ar is not None and ar < 0.99 * W * H); c100 += int(ar is not None and ar < W * H)
    r = dict(seq=seq, frames=n, active_lt95=c95, active_lt99=c99, active_lt100=c100)
    _ckpt.save(a.ckpt, seq, r); rows.append(r); print(r, flush=True)
df = pd.DataFrame(rows)
df.loc[len(df)] = dict(seq="ALL", frames=df.frames.sum(), active_lt95=df.active_lt95.sum(),
                       active_lt99=df.active_lt99.sum(), active_lt100=df.active_lt100.sum())
h = pd.read_csv(a.historical, comment="#", dtype={"seq": str})
h["hist_active"] = (h["active_%"] * h["frames"] / 100).round().astype(int)
m = df.merge(h[["seq", "frames", "hist_active"]], on="seq", how="left", suffixes=("", "_hist"))
for c in ["active_lt95", "active_lt99", "active_lt100"]: m[f"match_{c}"] = m[c] == m["hist_active"]
with open(a.out, "w") as f:
    f.write("# " + ", ".join(f"{k}={v}" for k, v in RetinaCore.golden_baseline().stamp().items()) + f", warmup={a.warmup}\n")
m.to_csv(a.out, mode="a", index=False); print(m.to_string(index=False))
print("EXACT per-sequence match at 95%:", bool(m[m.seq != "ALL"]["match_active_lt95"].all()))
