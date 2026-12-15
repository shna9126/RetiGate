#!/usr/bin/env python3
"""RE-IMPLEMENTATION (not the original script) of the Middlebury flow-derived-GT evaluation.

The original evaluator is not in the repository. This follows the protocol stated in the
IVC supplementary (Sec. A / supp:cross_domain) literally; undocumented constants are exposed
as flags and MUST be reported with any result:
  * GT flow: other-gt-flow/<seq>/flow10.flo (8 sequences with public GT)
  * foreground pixel: ||flow - median(flow)||_2 > --fg-thresh-px (1.0 per supplementary);
    unknown-flow pixels (|u| or |v| > 1e9) excluded
  * GT regions: connected components (8-connectivity) of the foreground mask with
    area >= --min-region-px  [UNDOCUMENTED in manuscript; recover it with --sweep-min-region,
    which reports the per-sequence region count only, checked against the published 19 regions;
    recall is never used to choose it]
  * scoring: IoG >= 0.5 of each region's bounding box inside the gate ROI, golden baseline
  * frames: Dimetrodon/Venus (frame10/11 only) looped 12x; others use their natural frames
    frame07..frame10; ROI scored at --eval-frame (10 by default) [UNDOCUMENTED choice]
"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
SEQS = ["Dimetrodon", "Grove2", "Grove3", "Hydrangea", "RubberWhale", "Urban2", "Urban3", "Venus"]
LOOPED = {"Dimetrodon", "Venus"}
def read_flo(p):
    with open(p, "rb") as f:
        assert np.fromfile(f, np.float32, 1)[0] == 202021.25, "bad .flo"
        w, h = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, 2 * w * h).reshape(h, w, 2)
def regions(flow, thr, min_px):
    valid = (np.abs(flow) < 1e9).all(-1)
    med = np.median(flow[valid], axis=0)
    fg = (np.linalg.norm(flow - med, axis=-1) > thr) & valid
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    boxes = [(x, y, x + w, y + h) for (x, y, w, h, a) in st[1:] if a >= min_px]
    return boxes, fg.mean() * 100
def iog(b, r):
    if r is None: return False
    iw = max(0, min(b[2], r[2]) - max(b[0], r[0])); ih = max(0, min(b[3], r[3]) - max(b[1], r[1]))
    A = (b[2] - b[0]) * (b[3] - b[1]); return A > 0 and iw * ih / A >= 0.5
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="."); ap.add_argument("--root", default="data/middlebury")
ap.add_argument("--fg-thresh-px", type=float, default=1.0); ap.add_argument("--min-region-px", type=int, default=0)
ap.add_argument("--eval-frame", type=int, default=10); ap.add_argument("--loops", type=int, default=12)
ap.add_argument("--sweep-min-region", type=int, nargs="*", default=[])
ap.add_argument("--out", required=True); a = ap.parse_args()
sys.path.insert(0, str(Path(a.repo).resolve())); from retigate import RetinaCore
root = Path(a.root)
if a.sweep_min_region:
    pub = dict(zip(SEQS, [3, 3, 1, 2, 6, 1, 1, 2]))
    rows = []
    for m in a.sweep_min_region:
        cnt = {s: len(regions(read_flo(root / "other-gt-flow" / s / "flow10.flo"), a.fg_thresh_px, m)[0]) for s in SEQS}
        rows.append(dict(min_region_px=m, **cnt, total=sum(cnt.values()), matches_published_counts=cnt == pub))
    pd.DataFrame(rows).to_csv(a.out, index=False); print(pd.DataFrame(rows).to_string(index=False)); sys.exit()
rows = []
for s in SEQS:
    boxes, fg_pct = regions(read_flo(root / "other-gt-flow" / s / "flow10.flo"), a.fg_thresh_px, a.min_region_px)
    d = root / "other-data" / s
    if s in LOOPED:
        seq = [d / "frame10.png", d / "frame11.png"] * a.loops
        seq = seq[:-1] if a.eval_frame == 10 else seq
    else:
        seq = [d / f"frame{k:02d}.png" for k in range(7, a.eval_frame + 1)]
    rc = RetinaCore.golden_baseline(); roi = None
    for p in seq:
        img = cv2.imread(str(p)); out = rc.process_frame(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        roi = rc.get_roi_bbox(out, frame_shape=img.shape)
    tp = sum(iog(b, roi) for b in boxes)
    rows.append(dict(sequence=s, gt_regions=len(boxes), recalled=tp, recall_pct=100 * tp / max(1, len(boxes)),
                     flow_fg_area_pct=fg_pct, frames_processed=len(seq)))
df = pd.DataFrame(rows)
tot = dict(sequence="MICRO", gt_regions=df.gt_regions.sum(), recalled=df.recalled.sum(),
           recall_pct=100 * df.recalled.sum() / max(1, df.gt_regions.sum()))
df = pd.concat([df, pd.DataFrame([tot])])
with open(a.out, "w") as f:
    f.write(f"# REIMPLEMENTATION; fg_thresh_px={a.fg_thresh_px}, min_region_px={a.min_region_px}, eval_frame={a.eval_frame}, loops={a.loops}, "
            + ", ".join(f"{k}={v}" for k, v in RetinaCore.golden_baseline().stamp().items()) + "\n")
df.to_csv(a.out, mode="a", index=False); print(df.to_string(index=False))
