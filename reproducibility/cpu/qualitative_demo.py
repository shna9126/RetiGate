#!/usr/bin/env python3
"""Authentic qualitative demonstration of RetiGate v2.0: every pixel drawn here is either a source
dataset frame or a direct output of RetinaCore (no generative models, no upscaling, no retouching).

For each pre-declared selection (sequence + frame range, fixed in the notebook BEFORE running),
the gate processes the sequence from frame 0 (so the temporal state is warm) and renders, per frame:
  [1] input frame + ground-truth boxes (yellow)
  [2] ganglion response M_Motion (RetinaCore output), colour map INFERNO on clip(M / (2*tau), 0, 1), i.e. tau maps to mid-intensity
  [3] active mask (M_Motion > tau, white) over the dimmed frame + the 35x35-dilated mask outline
      (same dilation as get_roi_bbox)
  [4] input + shipped ROI from get_roi_bbox (green) + GT boxes (yellow, red if not contained)
Optional [5]/[6]: dense vs gated detections from YOLO11m (only if --det != none).
Outputs: per-selection GIF (10 fps, panels downscaled 0.5x with INTER_AREA for size; stated in
the sidecar), a native-resolution figure (one frame per selection, no resampling; rows padded),
per-frame CSV, and provenance JSON with the SHA-256 of every source frame used.
"""
import argparse, hashlib, json, sys, subprocess
from pathlib import Path
import cv2, numpy as np, pandas as pd
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="."); ap.add_argument("--out", required=True)
ap.add_argument("--select", nargs="+", required=True, help="dataset:seq:start:end, e.g. kitti:0015:100:159")
ap.add_argument("--kitti", default="data/kitti/data_tracking_image"); ap.add_argument("--davis", default="data/davis/DAVIS")
ap.add_argument("--det", choices=["none", "figure", "all"], default="none")
ap.add_argument("--weights", default="yolo11m.pt"); ap.add_argument("--imgsz", type=int, default=1248); ap.add_argument("--conf", type=float, default=0.40)
ap.add_argument("--gif-scale", type=float, default=0.5); ap.add_argument("--fps", type=int, default=10)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.repo).resolve())); from retigate import RetinaCore
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
KCLS = ["Car", "Van", "Truck", "Tram", "Pedestrian", "Person_sitting", "Cyclist"]
YEL, GRN, RED, CYN, WHT = (0, 215, 255), (0, 200, 0), (0, 0, 255), (255, 200, 0), (255, 255, 255)
model = None
if a.det != "none":
    from ultralytics import YOLO
    model = YOLO(a.weights)

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def header(img, text):
    bar = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, img])
def boxes_kitti(seq):
    d = pd.read_csv(Path(a.kitti) / "label_02" / f"{seq}.txt", sep=" ", header=None)
    d = d[d[2].isin(KCLS)]; return {int(f): g[[6, 7, 8, 9]].values.tolist() for f, g in d.groupby(0)}
def boxes_davis(mask_path):  # identical rule to Exp 16 get_boxes_from_mask
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE); bx = []
    if m is None: return bx
    for u in np.unique(m):
        if u == 0: continue
        ys, xs = np.where(m == u); bx.append([int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())])
    return bx
def contained(b, r): return r is not None and b[0] >= r[0] - 5 and b[1] >= r[1] - 5 and b[2] <= r[2] + 5 and b[3] <= r[3] + 5
def detect(img, roi):
    def pred(x, off):
        res = model.predict(x, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        return [(*(np.array(b) + [off[0], off[1], off[0], off[1]]).tolist(), float(c)) for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
    dense = pred(img, (0, 0))
    gated = pred(img[roi[1]:roi[3], roi[0]:roi[2]], (roi[0], roi[1])) if roi is not None else dense
    return dense, gated

meta = dict(script_sha256=sha(__file__), stamp=RetinaCore.golden_baseline().stamp(),
            git=subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
            heatmap="INFERNO on clip(M_Motion/(2*tau),0,1); tau=0.10 -> mid-intensity", gif_scale=a.gif_scale, gif_resampling="cv2.INTER_AREA",
            figure_resampling="none (rows padded to equal width)", det=a.det, det_weights=a.weights if model else None,
            det_imgsz=a.imgsz if model else None, det_conf=a.conf if model else None, selections=[])
fig_rows, per_frame = [], []
for sel in a.select:
    ds, seq, s0, s1 = sel.split(":"); s0, s1 = int(s0), int(s1)
    if ds == "kitti":
        paths = sorted((Path(a.kitti) / "image_02" / seq).glob("*.png")); gtmap = boxes_kitti(seq); gt_of = lambda i, p: gtmap.get(i, [])
    else:
        paths = sorted((Path(a.davis) / "JPEGImages" / "480p" / seq).glob("*.jpg"))
        gt_of = lambda i, p: boxes_davis(Path(a.davis) / "Annotations" / "480p" / seq / (p.stem + ".png"))
    if not paths: print("SKIP (no frames):", sel); continue
    s1 = min(s1, len(paths) - 1); s0 = min(s0, s1); mid = (s0 + s1) // 2
    rc = RetinaCore.golden_baseline(); kern = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
    frames_gif, srcs = [], []
    for i, p in enumerate(paths[:s1 + 1]):
        img = cv2.imread(str(p)); H, W = img.shape[:2]
        o = rc.process_frame(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)); roi = rc.get_roi_bbox(o, frame_shape=img.shape)
        if i < s0: continue
        gts = gt_of(i, p); am = o["active_mask"]
        dil = cv2.dilate(am.astype(np.uint8) * 255, kern)
        roi_pct = 100.0 if roi is None else 100 * (roi[2] - roi[0]) * (roi[3] - roi[1]) / (H * W)
        act_pct = 100 * am.mean(); n_in = sum(contained(b, roi) for b in gts)
        p1 = img.copy()
        for b in gts: cv2.rectangle(p1, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), YEL, 2)
        p2 = cv2.applyColorMap((np.clip(o["M_Motion"] / (2 * rc.threshold), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        p3 = (img * 0.35).astype(np.uint8); p3[am] = WHT
        cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(p3, cnts, -1, CYN, 1)
        p4 = img.copy()
        if roi is not None: cv2.rectangle(p4, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1), GRN, 3)
        for b in gts: cv2.rectangle(p4, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), YEL if contained(b, roi) else RED, 2)
        tag = f"{ds.upper()} {seq} f{i}"
        panels = [header(p1, f"{tag}  input + GT ({len(gts)})"), header(p2, "ganglion response M_Motion"),
                  header(p3, f"active px {act_pct:.2f}%  (+35x35 dilation outline)"),
                  header(p4, f"ROI {roi_pct:.1f}% of frame | GT contained {n_in}/{len(gts)}")]
        rec = dict(selection=sel, dataset=ds, sequence=seq, frame=i, source=str(p), source_sha256=sha(p), roi=None if roi is None else list(map(int, roi)),
                   roi_area_pct=roi_pct, active_px_pct=act_pct, gt=len(gts), gt_contained=n_in)
        if model is not None and (a.det == "all" or i == mid):
            dense, gated = detect(img, roi); p5, p6 = img.copy(), img.copy()
            for x1, y1, x2, y2, c in dense: cv2.rectangle(p5, (int(x1), int(y1)), (int(x2), int(y2)), RED, 2)
            if roi is not None: cv2.rectangle(p6, (roi[0], roi[1]), (roi[2] - 1, roi[3] - 1), GRN, 2)
            for x1, y1, x2, y2, c in gated: cv2.rectangle(p6, (int(x1), int(y1)), (int(x2), int(y2)), CYN, 2)
            panels += [header(p5, f"dense YOLO11m ({len(dense)} det, conf {a.conf})"), header(p6, f"gated YOLO11m on ROI crop ({len(gated)} det)")]
            rec.update(dense_det=len(dense), gated_det=len(gated))
        per_frame.append(rec); srcs.append(rec)
        grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:4])])
        frames_gif.append(cv2.resize(grid, None, fx=a.gif_scale, fy=a.gif_scale, interpolation=cv2.INTER_AREA))
        if i == mid: fig_rows.append(np.hstack(panels))
    gif = out / f"retigate_{ds}_{seq}_f{s0}-{s1}.gif"
    ims = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames_gif]
    ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    meta["selections"].append(dict(selection=sel, gif=gif.name, frames=len(frames_gif), figure_frame=mid))
    print("wrote", gif, flush=True)
if fig_rows:
    Wm = max(r.shape[1] for r in fig_rows)
    rows = [np.hstack([r, np.full((r.shape[0], Wm - r.shape[1], 3), 255, np.uint8)]) for r in fig_rows]
    cv2.imwrite(str(out / "retigate_qualitative_figure.png"), np.vstack(rows))
pd.DataFrame(per_frame).to_csv(out / "qualitative_per_frame.csv", index=False)
(out / "qualitative_provenance.json").write_text(json.dumps(meta, indent=2))
(out / "AUTHENTICITY.md").write_text(
    "# Authenticity statement\n\nAll images in this folder were produced by `qualitative_demo.py` "
    f"(sha256 {meta['script_sha256']}) from RetiGate commit {meta['git']} with the golden baseline "
    f"{meta['stamp']}.\nPixels are source dataset frames or direct RetinaCore outputs (M_Motion, active_mask, "
    "35x35 dilation, get_roi_bbox), drawn with OpenCV primitives. No generative model, super-resolution or manual "
    "editing was used. GIF frames are downscaled by the stated factor (INTER_AREA); the figure is native resolution.\n"
    "Every source frame is listed with its SHA-256 in qualitative_per_frame.csv.\n\n"
    "Licences: KITTI-derived media are CC BY-NC-SA 3.0 (attribute Geiger et al.; non-commercial; share-alike) and must "
    "not be placed under the repository's MIT licence. DAVIS-derived media: cite Pont-Tuset et al. 2017.\n")
print("figure rows:", len(fig_rows))
