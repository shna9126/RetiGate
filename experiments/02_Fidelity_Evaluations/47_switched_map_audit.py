#!/usr/bin/env python3
"""
experiments/02_Fidelity_Evaluations/47_switched_map_audit.py

End-to-end mAP audit of the switched ROI system.

Runs the same dense-vs-sparse mAP@50 protocol as script 14 but replaces
the RetinaCore.get_roi_bbox path with a per-sequence-chosen morphology:

  --mode dilate       always dilate@35              (== script 14 baseline)
  --mode close        always close@45
  --mode switched     per-sequence parallax switch:
                        parallax >= tau_switch -> close@45, else dilate@35
  --mode switched3way per-sequence three-way switch:
                        parallax >= tau_high -> close@45
                        parallax <  tau_low  -> contrast-gain E4
                        else                  -> dilate@35

Parallax comes from results/07_Neuro/parallax_kitti_all.csv (script 44).

Colab-friendly: this is the CPU-heavy path (YOLO inference). Locally
this will run but slowly. Three runs of --mode {dilate, close, switched}
give the numbers the reviewer wants for the paper's detection table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from ultralytics import YOLO

sys.path.append(str(Path(__file__).resolve().parents[2]))
from retigate import RetinaCore
from retigate.metrics import DetectionEvaluator

DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
LBL_DIR = DATA_ROOT / "label_02"
PARALLAX_CSV = Path("results/07_Neuro/parallax_kitti_all.csv")

YOLO_TO_KITTI = {0: 1, 1: 2, 2: 0, 5: 0, 7: 0}
LABEL_MAPPING = {
    "Car": 0, "Van": 0, "Truck": 0, "Tram": 0,
    "Pedestrian": 1, "Person_sitting": 1,
    "Cyclist": 2,
}
MODEL_CANDIDATES = [Path("models/yolo11m.pt"), Path("yolo11m.pt")]

# ROI extraction parameters — match RetinaCore.get_roi_bbox defaults.
K_DILATE = 35
K_CLOSE = 45
PAD = 40
MAX_AREA_FRAC = 0.10
POST_MIN_COMPONENT_PX = 200

# E4 config for the three-way variant (val-selected on 0006 low-parallax).
E4_SIGMA_FRAC = 0.25
E4_TAU_NORM = 2.0
E4_EPS = 1e-4


def parse_tracking_labels(label_path):
    try:
        df = pd.read_csv(label_path, sep=" ", header=None)
        df = df[[0, 2, 6, 7, 8, 9]]
        df.columns = ["frame", "type", "x1", "y1", "x2", "y2"]
        df = df[df["type"].isin(LABEL_MAPPING.keys())].copy()
        df["class_id"] = df["type"].map(LABEL_MAPPING)
        return df
    except Exception:
        return pd.DataFrame()


def process_yolo_results(res, offset=(0, 0)):
    if len(res.boxes) > 0:
        pred_boxes = res.boxes.xyxy.clone().cpu()
        pred_boxes[:, [0, 2]] += offset[0]
        pred_boxes[:, [1, 3]] += offset[1]
        pred_scores = res.boxes.conf.cpu()
        raw_labels = res.boxes.cls.cpu().tolist()
        mapped_labels = [YOLO_TO_KITTI.get(int(l), -1) for l in raw_labels]
        pred_labels = torch.tensor(mapped_labels, dtype=torch.int64)
        valid = pred_labels != -1
        return pred_boxes[valid], pred_scores[valid], pred_labels[valid]
    return (torch.empty((0, 4)), torch.empty(0),
            torch.empty(0, dtype=torch.int64))


def roi_union_from_mask(processed, frame_shape, pad, max_area_frac,
                        post_min):
    H, W = frame_shape[:2]
    cnts, _ = cv2.findContours(processed, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    lim = max_area_frac * H * W
    accepted, oversized = [], []
    for c in cnts:
        a = float(cv2.contourArea(c))
        if a <= post_min:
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


def op_choice_for_seq(mode, parallax, tau_switch, tau_low, tau_high):
    if mode == "dilate":
        return "dilate"
    if mode == "close":
        return "close"
    if mode == "switched":
        return "close" if parallax >= tau_switch else "dilate"
    if mode == "switched3way":
        if parallax >= tau_high:
            return "close"
        if parallax < tau_low:
            return "e4"
        return "dilate"
    raise ValueError(mode)


def extract_roi_dilate(active_mask, frame_shape):
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (K_DILATE, K_DILATE))
    processed = cv2.dilate(active_mask, kern, iterations=1)
    return roi_union_from_mask(processed, frame_shape, PAD, MAX_AREA_FRAC,
                               POST_MIN_COMPONENT_PX)


def extract_roi_close(active_mask, frame_shape):
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (K_CLOSE, K_CLOSE))
    processed = cv2.morphologyEx(active_mask, cv2.MORPH_CLOSE, kern)
    return roi_union_from_mask(processed, frame_shape, PAD, MAX_AREA_FRAC,
                               POST_MIN_COMPONENT_PX)


def extract_roi_e4(retina, gray, frame_shape):
    """Contrast-gain E4 path: re-derive active_mask under local contrast
    normalization then apply dilate@35."""
    img = gray.astype(np.float32) / 255.0
    m_c = cv2.sepFilter2D(img, -1, retina.m_center_k1d, retina.m_center_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(img, -1, retina.m_surround_k1d,
                          retina.m_surround_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_bi = np.abs(m_c - m_s)
    if retina.amacrine_state is None:
        retina.amacrine_state = np.zeros_like(m_bi)
    retina.amacrine_state = (retina.amacrine_decay * m_bi
                             + (1 - retina.amacrine_decay)
                             * retina.amacrine_state)
    inh = retina.amacrine_state + retina.global_weight * float(
        retina.amacrine_state.mean())
    gang = np.maximum(0.0, m_bi - inh)
    H, W = gray.shape
    sigma = E4_SIGMA_FRAC * W
    local = cv2.GaussianBlur(m_bi, (0, 0), sigmaX=sigma, sigmaY=sigma,
                             borderType=cv2.BORDER_REFLECT)
    m_norm = gang / (local + E4_EPS)
    active = (m_norm > E4_TAU_NORM).astype(np.uint8) * 255
    return extract_roi_dilate(active, frame_shape)


def main(args):
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f">>> switched-mAP audit  mode={args.mode}  device={device}  "
          f"tau_switch={args.tau_switch}  tau_low={args.tau_low}  "
          f"tau_high={args.tau_high}")
    model_path = next((str(p) for p in MODEL_CANDIDATES if p.exists()),
                      "yolo11m.pt")
    model = YOLO(model_path).to(device)

    parallax = pd.read_csv(PARALLAX_CSV, comment="#")
    parallax["sequence"] = parallax["sequence"].astype(str).str.zfill(4)
    par_map = dict(zip(parallax["sequence"], parallax["parallax_index_px"]))

    eval_dense = DetectionEvaluator()
    eval_sparse = DetectionEvaluator()
    per_seq_rows = []

    sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    if args.sequences:
        wanted = set(s.strip() for s in args.sequences.split(",") if s.strip())
        sequences = [s for s in sequences if s in wanted]
    elif args.split == "test":
        sequences = sequences[7:]
    elif args.split == "val":
        sequences = sequences[:7]

    for seq in sequences:
        label_file = LBL_DIR / f"{seq}.txt"
        if not label_file.exists():
            continue

        parallax_here = float(par_map.get(seq, float("nan")))
        op = op_choice_for_seq(args.mode, parallax_here,
                               args.tau_switch, args.tau_low, args.tau_high)
        print(f"  seq {seq}  parallax={parallax_here:.3f}  -> op={op}")

        retina = RetinaCore.golden_baseline(use_vos=True)
        retina.threshold = args.tau
        gt_df = parse_tracking_labels(label_file)
        img_paths = sorted(list((IMG_DIR / seq).glob("*.png")))
        if args.max_frames > 0:
            img_paths = img_paths[:args.max_frames]

        seq_eval_dense = DetectionEvaluator()
        seq_eval_sparse = DetectionEvaluator()
        seq_frames_used = 0
        seq_gt = 0
        seq_roi_area_sum = 0.0
        seq_roi_area_n = 0

        for i, path in enumerate(tqdm(img_paths, desc=f"seq {seq}",
                                      leave=False)):
            img = cv2.imread(str(path))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            rout = retina.process_frame(gray)
            active_mask = (rout["active_mask"].astype(np.uint8)) * 255

            if i < args.warmup:
                continue

            frame_gt = gt_df[gt_df["frame"] == i]
            if frame_gt.empty:
                continue
            seq_frames_used += 1
            seq_gt += len(frame_gt)

            gt_boxes = torch.tensor(
                frame_gt[["x1", "y1", "x2", "y2"]].values,
                dtype=torch.float32).cpu()
            gt_labels = torch.tensor(frame_gt["class_id"].values,
                                     dtype=torch.int64).cpu()

            # PASS 1: dense (baseline for retention).
            res_dense = model.predict(img, verbose=False, conf=args.conf,
                                      device=device, imgsz=args.imgsz)[0]
            d_boxes, d_scores, d_labels = process_yolo_results(res_dense)
            eval_dense.update(d_boxes, d_scores, d_labels, gt_boxes,
                              gt_labels)
            seq_eval_dense.update(d_boxes, d_scores, d_labels, gt_boxes,
                                  gt_labels)

            # PASS 2: sparse — extract ROI under the chosen op.
            if op == "dilate":
                roi = extract_roi_dilate(active_mask, img.shape)
            elif op == "close":
                roi = extract_roi_close(active_mask, img.shape)
            elif op == "e4":
                # E4 re-derives active from the same DoG state; reuses
                # retina.amacrine_state after the earlier process_frame call.
                # Do not double-update the state; use a fresh compute here.
                roi = extract_roi_e4(retina, gray, img.shape)
            else:
                roi = None

            if roi is not None:
                H_f, W_f = img.shape[:2]
                seq_roi_area_sum += ((roi[2] - roi[0]) * (roi[3] - roi[1])
                                     / float(W_f * H_f) * 100.0)
                seq_roi_area_n += 1
                crop = img[roi[1]:roi[3], roi[0]:roi[2]]
                if crop.size > 0:
                    res_sparse = model.predict(
                        crop, verbose=False, conf=args.conf,
                        device=device, imgsz=args.imgsz)[0]
                    s_boxes, s_scores, s_labels = process_yolo_results(
                        res_sparse, offset=(roi[0], roi[1]))
                    eval_sparse.update(s_boxes, s_scores, s_labels,
                                       gt_boxes, gt_labels)
                    seq_eval_sparse.update(s_boxes, s_scores, s_labels,
                                           gt_boxes, gt_labels)
                else:
                    eval_sparse.update(torch.empty((0, 4)), torch.empty(0),
                                       torch.empty(0, dtype=torch.int64),
                                       gt_boxes, gt_labels)
                    seq_eval_sparse.update(
                        torch.empty((0, 4)), torch.empty(0),
                        torch.empty(0, dtype=torch.int64),
                        gt_boxes, gt_labels)
            else:
                eval_sparse.update(torch.empty((0, 4)), torch.empty(0),
                                   torch.empty(0, dtype=torch.int64),
                                   gt_boxes, gt_labels)
                seq_eval_sparse.update(
                    torch.empty((0, 4)), torch.empty(0),
                    torch.empty(0, dtype=torch.int64),
                    gt_boxes, gt_labels)

        seq_m50_d = seq_eval_dense.compute().get("map_50", 0.0) * 100
        seq_m50_s = seq_eval_sparse.compute().get("map_50", 0.0) * 100
        per_seq_rows.append({
            "sequence": seq,
            "parallax_index_px": parallax_here,
            "op": op,
            "frames_used": seq_frames_used,
            "gt_objects": seq_gt,
            "dense_map50": seq_m50_d,
            "sparse_map50": seq_m50_s,
            "retention_pct": (seq_m50_s / seq_m50_d * 100
                              if seq_m50_d > 0 else float("nan")),
            "mean_roi_area_%": (seq_roi_area_sum / seq_roi_area_n
                                if seq_roi_area_n else float("nan")),
        })

    m50_d = eval_dense.compute()["map_50"] * 100
    m50_s = eval_sparse.compute()["map_50"] * 100
    retention = (m50_s / m50_d) * 100 if m50_d > 0 else 0.0

    per_seq_df = pd.DataFrame(per_seq_rows)
    med_ret = (float(per_seq_df["retention_pct"].median())
               if not per_seq_df.empty else float("nan"))
    iqr_ret = (float(per_seq_df["retention_pct"].quantile(0.75)
                     - per_seq_df["retention_pct"].quantile(0.25))
               if not per_seq_df.empty else float("nan"))
    n_seq = int(per_seq_df["sequence"].nunique()) if not per_seq_df.empty else 0
    n_frames = int(per_seq_df["frames_used"].sum()) if not per_seq_df.empty else 0
    n_gt = int(per_seq_df["gt_objects"].sum()) if not per_seq_df.empty else 0

    print("\n" + "=" * 78)
    print(f"SWITCHED-mAP AUDIT ({args.split.upper()} | mode={args.mode})")
    print(f"Dense mAP: {m50_d:.2f}% | Sparse mAP: {m50_s:.2f}% | "
          f"Retention: {retention:.2f}%")
    print(f"Per-seq retention median/IQR: {med_ret:.2f}% / {iqr_ret:.2f}pp")
    print(f"n_seq={n_seq}  n_frames={n_frames}  n_gt={n_gt}")
    print("=" * 78)
    print("\nPER-SEQUENCE:")
    print(per_seq_df.to_string(index=False,
                               float_format=lambda x: f"{x:.2f}"))

    out_dir = Path("results/02_Accuracy_Logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.mode}"
    if args.mode == "switched":
        tag += f"_tau{args.tau_switch}"
    if args.mode == "switched3way":
        tag += f"_tl{args.tau_low}_th{args.tau_high}"
    summary_p = out_dir / f"table_switched_map_{tag}.csv"
    perseq_p = out_dir / f"table_switched_map_{tag}_per_seq.csv"
    pd.DataFrame([{
        "mode": args.mode, "dense_map50": m50_d, "sparse_map50": m50_s,
        "retention_pct": retention,
        "retention_median": med_ret, "retention_iqr_pp": iqr_ret,
        "n_seq": n_seq, "n_frames": n_frames, "n_gt": n_gt,
        "tau_switch": args.tau_switch,
        "tau_low": args.tau_low, "tau_high": args.tau_high,
        "imgsz": args.imgsz, "conf": args.conf,
    }]).to_csv(summary_p, index=False)
    per_seq_df.to_csv(perseq_p, index=False)
    print(f"\nSaved -> {summary_p}")
    print(f"Saved -> {perseq_p}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--sequences", type=str, default="",
                    help="Comma-separated sequence IDs (overrides --split).")
    ap.add_argument("--mode", choices=["dilate", "close", "switched",
                                        "switched3way"], default="switched")
    ap.add_argument("--tau-switch", type=float, default=0.30)
    ap.add_argument("--tau-low", type=float, default=0.20)
    ap.add_argument("--tau-high", type=float, default=1.00)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--imgsz", type=int, default=1248)
    ap.add_argument("--max-frames", type=int, default=0)
    main(ap.parse_args())
