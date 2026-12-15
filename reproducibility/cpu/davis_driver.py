#!/usr/bin/env python3
"""Resumable driver for the DAVIS 2017 IoG-Recall sweep (Experiment 16).

Uses the ORIGINAL helpers (get_boxes_from_mask, iog, paths) imported from
experiments/02_Fidelity_Evaluations/16_davis_pareto_sweep.py and reproduces its per-sequence loop
line for line (fresh golden baseline per sequence, every frame processed, IoG>=0.5 micro-average),
caching each (tau, sequence). Writes table6b_davis_pareto_v2.csv and per-sequence CSVs in the
original column layout. Default taus = 0.10 only (manuscript operating point); --taus to sweep.
"""
import argparse, importlib.util, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import _ckpt
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--outdir", required=True)
ap.add_argument("--taus", type=float, nargs="+", default=[0.10]); a = ap.parse_args()
sys.path.insert(0, str(Path.cwd())); from retigate import RetinaCore
spec = importlib.util.spec_from_file_location("exp16", "experiments/02_Fidelity_Evaluations/16_davis_pareto_sweep.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from retigate.datasets.davis import DAVISDataset
seqs = DAVISDataset.list_sequences(); print("DAVIS sequences:", len(seqs))
final = []; out = Path(a.outdir)
for tau in a.taus:
    recs = []
    for sequence in seqs:
        key = f"tau{tau}_{sequence}"
        if _ckpt.done(a.ckpt, key): recs.append(_ckpt.load(a.ckpt, key)); continue
        retina = RetinaCore.golden_baseline(); retina.threshold = tau
        seq_tp = seq_gt = 0; spars = []
        for img_p in sorted((m.IMAGE_DIR / sequence).glob("*.jpg")):
            img = cv2.imread(str(img_p))
            if img is None: continue
            gt_boxes = m.get_boxes_from_mask(m.ANNOT_DIR / sequence / img_p.name.replace(".jpg", ".png"))
            rout = retina.process_frame(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            roi = retina.get_roi_bbox(rout, frame_shape=img.shape)
            spars.append(rout["sparsity"] * 100)
            if not gt_boxes: continue
            for b in gt_boxes:
                seq_gt += 1; seq_tp += int(m.iog(b, roi))
        r = dict(sequence=sequence, recall=(seq_tp / seq_gt * 100 if seq_gt else 0.0), sparsity=float(np.mean(spars)),
                 tp=seq_tp, gt_count=seq_gt, n_frames=len(spars), sparsity_sum=float(np.sum(spars)))
        _ckpt.save(a.ckpt, key, r); recs.append(r); print(key, f"{r['recall']:.1f}%", flush=True)
    sd = pd.DataFrame(recs); sd.drop(columns=["n_frames", "sparsity_sum"]).to_csv(out / f"davis_pareto_perseq_tau{tau}.csv", index=False)
    nf = sd.n_frames.sum()
    final.append({"Threshold": tau, "Sparsity (%)": sd.sparsity_sum.sum() / nf,
                  "Recall_micro (%)": sd.tp.sum() / sd.gt_count.sum() * 100,
                  "Recall_mean (%)": sd.recall.mean(), "Recall_std (%)": sd.recall.std(),
                  "N_sequences": len(seqs), "N_frames": int(nf), "N_gt_objects": int(sd.gt_count.sum())})
df = pd.DataFrame(final); df.to_csv(out / "table6b_davis_pareto_v2.csv", index=False); print(df.to_string(index=False))
