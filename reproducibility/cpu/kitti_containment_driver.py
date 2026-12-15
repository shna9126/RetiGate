#!/usr/bin/env python3
"""Resumable driver for the KITTI headline GT-containment audit (Experiment 20).

Calls the ORIGINAL run_split() from experiments/02_Fidelity_Evaluations/20_kitti_tracking_audit.py
one sequence at a time (identical logic: fresh golden baseline per sequence, frames with mapped GT,
5-px containment, IoG>=0.5), caching each sequence's row, and writes the same
fidelity_recall_v3.csv layout (VAL 0000-0006, TEST 0007-0020). Must run with cwd = repo root.
"""
import argparse, importlib.util, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); import _ckpt
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); sys.path.insert(0, str(Path.cwd()))
spec = importlib.util.spec_from_file_location("exp20", "experiments/02_Fidelity_Evaluations/20_kitti_tracking_audit.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
seqs = sorted(d.name for d in m.IMG_DIR.iterdir() if d.is_dir())
rows = []
for split, ss in [("VAL", seqs[:7]), ("TEST", seqs[7:])]:
    for s in ss:
        key = f"{split}_{s}"
        if _ckpt.done(a.ckpt, key):
            rows.extend(_ckpt.load(a.ckpt, key)); print(key, "checkpoint", flush=True); continue
        df = m.run_split([s], split); rec = df.to_dict("records")
        _ckpt.save(a.ckpt, key, rec); rows.extend(rec)
out = pd.DataFrame(rows); out.to_csv(a.out, index=False)
t = out[out.split == "TEST"]
print(f"TEST containment: mean-of-seq {t.contain_recall.mean():.2f}% | micro {100*t.contain_tp.sum()/t.total_gt.sum():.2f}% | GT {t.total_gt.sum()}")
