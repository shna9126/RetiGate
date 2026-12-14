#!/usr/bin/env python3
import argparse
import cv2
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from ultralytics import YOLO
import sys

sys.path.append(str(Path(__file__).resolve().parents[2]))

from retigate import RetinaCore
from retigate.metrics import DetectionEvaluator
from retigate.datasets.kitti import KITTIDataset

# --- CONFIGURATION ---
DATA_ROOT = Path("data/kitti/data_tracking_image")
IMG_DIR = DATA_ROOT / "image_02"
LBL_DIR = DATA_ROOT / "label_02"

YOLO_TO_KITTI = {0: 1, 1: 2, 2: 0, 5: 0, 7: 0}
LABEL_MAPPING = {
    "Car": 0, "Van": 0, "Truck": 0, "Tram": 0,
    "Pedestrian": 1, "Person_sitting": 1,
    "Cyclist": 2
}

MODEL_CANDIDATES = [Path("models/yolo11m.pt"), Path("yolo11m.pt")]

WARMUP_FRAMES = 8  # Slightly more aggressive warmup for lambda=0.1

def parse_tracking_labels(label_path):
    try:
        df = pd.read_csv(label_path, sep=' ', header=None)
        df = df[[0, 2, 6, 7, 8, 9]]
        df.columns = ['frame', 'type', 'x1', 'y1', 'x2', 'y2']
        df = df[df['type'].isin(LABEL_MAPPING.keys())].copy()
        df['class_id'] = df['type'].map(LABEL_MAPPING)
        return df
    except:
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
        
        valid_idx = pred_labels != -1
        return pred_boxes[valid_idx], pred_scores[valid_idx], pred_labels[valid_idx]
    
    return torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.int64)

def main(args):
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model_path = next((str(p) for p in MODEL_CANDIDATES if p.exists()), "yolo11m.pt")
    model = YOLO(model_path).to(device)
    
    # Global Evaluators: Accumulate state across ALL sequences
    eval_dense = DetectionEvaluator()
    eval_sparse = DetectionEvaluator()

    per_seq_rows = []
    
    sequences = sorted([d.name for d in IMG_DIR.iterdir() if d.is_dir()])
    if args.split == "test":
        sequences = sequences[7:]
    elif args.split == "val":
        sequences = sequences[:7]
    print(f">>> TASK: Final mAP Audit | split={args.split} | warmup={args.warmup} | tau={args.tau} | imgsz={args.imgsz}")

    for seq in sequences:
        label_file = LBL_DIR / f"{seq}.txt"
        if not label_file.exists(): continue
        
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
        
        for i, path in enumerate(tqdm(img_paths, desc=f"Seq {seq}", leave=False)):
            img = cv2.imread(str(path))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # --- 1. ALWAYS process through retina for temporal warmup ---
            rout = retina.process_frame(gray)
            
            # --- 2. Warmup Skip Logic ---
            if i < args.warmup:
                continue

            frame_gt = gt_df[gt_df['frame'] == i]
            if frame_gt.empty: continue
            seq_frames_used += 1
            seq_gt += len(frame_gt)
            
            gt_boxes = torch.tensor(frame_gt[['x1', 'y1', 'x2', 'y2']].values, dtype=torch.float32).cpu()
            gt_labels = torch.tensor(frame_gt['class_id'].values, dtype=torch.int64).cpu()

            # --- PASS 1: DENSE ---
            res_dense = model.predict(img, verbose=False, conf=args.conf, device=device, imgsz=args.imgsz)[0]
            d_boxes, d_scores, d_labels = process_yolo_results(res_dense)
            eval_dense.update(d_boxes, d_scores, d_labels, gt_boxes, gt_labels)
            seq_eval_dense.update(d_boxes, d_scores, d_labels, gt_boxes, gt_labels)

            # --- PASS 2: SPARSE ---
            roi = retina.get_roi_bbox(rout, frame_shape=img.shape)
            
            if roi is not None:
                crop = img[roi[1]:roi[3], roi[0]:roi[2]]
                if crop.size > 0:
                    res_sparse = model.predict(crop, verbose=False, conf=args.conf, device=device, imgsz=args.imgsz)[0]
                    s_boxes, s_scores, s_labels = process_yolo_results(res_sparse, offset=(roi[0], roi[1]))
                    eval_sparse.update(s_boxes, s_scores, s_labels, gt_boxes, gt_labels)
                    seq_eval_sparse.update(s_boxes, s_scores, s_labels, gt_boxes, gt_labels)
                else:
                    eval_sparse.update(torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.int64), gt_boxes, gt_labels)
                    seq_eval_sparse.update(torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.int64), gt_boxes, gt_labels)
            else:
                eval_sparse.update(torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.int64), gt_boxes, gt_labels)
                seq_eval_sparse.update(torch.empty((0, 4)), torch.empty(0), torch.empty(0, dtype=torch.int64), gt_boxes, gt_labels)

        seq_m50_d = seq_eval_dense.compute().get('map_50', 0.0) * 100
        seq_m50_s = seq_eval_sparse.compute().get('map_50', 0.0) * 100
        per_seq_rows.append({
            "sequence": seq,
            "frames_used": seq_frames_used,
            "gt_objects": seq_gt,
            "dense_map50": seq_m50_d,
            "sparse_map50": seq_m50_s,
            "retention_pct": (seq_m50_s / seq_m50_d * 100) if seq_m50_d > 0 else np.nan,
        })

    # FINAL COMPUTE
    m50_d = eval_dense.compute()['map_50'] * 100
    m50_s = eval_sparse.compute()['map_50'] * 100
    retention = (m50_s / m50_d) * 100 if m50_d > 0 else 0

    per_seq_df = pd.DataFrame(per_seq_rows)
    med_ret = float(per_seq_df['retention_pct'].median()) if not per_seq_df.empty else np.nan
    iqr_ret = float(per_seq_df['retention_pct'].quantile(0.75) - per_seq_df['retention_pct'].quantile(0.25)) if not per_seq_df.empty else np.nan
    n_seq = int(per_seq_df['sequence'].nunique()) if not per_seq_df.empty else 0
    n_frames = int(per_seq_df['frames_used'].sum()) if not per_seq_df.empty else 0
    n_gt = int(per_seq_df['gt_objects'].sum()) if not per_seq_df.empty else 0

    print("\n" + "="*65)
    print(f"FINAL AUDIT RESULTS ({args.split.upper()} SPLIT AGGREGATE)")
    print(f"Dense mAP: {m50_d:.2f}% | Sparse mAP: {m50_s:.2f}%")
    print(f"ACCURACY RETENTION: {retention:.2f}%")
    print(f"Per-seq retention median/IQR: {med_ret:.2f}% / {iqr_ret:.2f}pp")
    print(f"Sample sizes: seq={n_seq}, frames={n_frames}, gt_objects={n_gt}")
    print("="*65)
    
    out_dir = Path('results/02_Accuracy_Logs')
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "Metric": "mAP@50", "Dense": f"{m50_d:.2f}%", 
        "Sparse": f"{m50_s:.2f}%", "Retention": f"{retention:.2f}%",
        "Retention median": f"{med_ret:.2f}%", "Retention IQR (pp)": f"{iqr_ret:.2f}",
        "n_seq": n_seq, "n_frames": n_frames, "n_gt": n_gt,
        "tau": args.tau, "imgsz": args.imgsz, "conf": args.conf
    }]).to_csv(out_dir / 'table_accuracy_retention_kitti.csv', index=False)
    per_seq_df.to_csv(out_dir / 'table_accuracy_retention_kitti_per_seq.csv', index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--warmup", type=int, default=WARMUP_FRAMES)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--imgsz", type=int, default=1248)
    ap.add_argument("--max-frames", type=int, default=0)
    main(ap.parse_args())