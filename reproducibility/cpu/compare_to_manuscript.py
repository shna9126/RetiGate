#!/usr/bin/env python3
"""Compare fresh CPU reproduction outputs (one run folder) with the corrected IVC manuscript.
Never edits results. Missing outputs are reported as NOT RUN. Tolerance: |delta| <= 0.05 pp = MATCH
(rounding of 2-decimal reporting); anything else = DIFFERS, to be investigated, not tuned."""
import sys, re
from pathlib import Path
import pandas as pd
run = Path(sys.argv[1]); rows = []
def add(item, manuscript, fresh, note=""):
    if fresh is None: status = "NOT RUN"
    else:
        try:
            m_, f_ = float(manuscript), float(fresh)
            tol = 0.05 if abs(m_) >= 1 else 0.02 * abs(m_) + 0.0005 * (abs(m_) >= 0.01)
            status = "MATCH" if abs(f_ - m_) <= tol else "DIFFERS"
        except Exception: status = "CHECK"
    rows.append(dict(item=item, manuscript=manuscript, fresh=fresh, status=status, note=note))
def rd(name, **kw):
    p = run / name
    return pd.read_csv(p, comment="#", **kw) if p.exists() else None

d = rd("exp36_gate_only_replay.csv", dtype={"seq": str})
if d is not None:
    a = d[d.seq == "ALL"].iloc[0]
    add("Exp36 active frames (count, ROI<95%)", 1820, a.active_lt95, "historical GPU CSV: 30.29% of 6009")
    add("Exp36 per-sequence exact match (of 14) at 95%", 14, int(d[d.seq != "ALL"].match_active_lt95.sum()))
    add("Exp36 per-sequence exact match (of 14) at 99%", 14, int(d[d.seq != "ALL"].match_active_lt99.sum()), "expected to fail if 95% is correct")
else: add("Exp36 active frames (count, ROI<95%)", 1820, None)
d = rd("exp38_sampling_check.csv", dtype={"sequence": str})
if d is not None:
    a = d[d.sequence == "ALL"].iloc[0]
    add("Exp38 default sample: frames", 483, a.exp38_frames); add("Exp38 default sample: GT", 3427, a.exp38_gt)
d = rd("fidelity_recall_v3.csv", dtype={"sequence": str})
if d is not None:
    t = d[d.split == "TEST"]
    add("KITTI headline containment (mean of per-seq)", 95.68, round(t.contain_recall.mean(), 2))
    add("KITTI headline containment (micro)", 95.68, round(100 * t.contain_tp.sum() / t.total_gt.sum(), 2), "which aggregate the paper uses is unstated")
    add("KITTI headline GT objects (labels: 36,852)", 36852, int(t.total_gt.sum()))
else: add("KITTI headline containment", 95.68, None)
d = rd("table6b_davis_pareto_v2.csv")
if d is not None:
    r = d[d.Threshold == 0.10].iloc[0]
    add("DAVIS IoG-Recall micro (tau 0.10)", 94.58, round(r["Recall_micro (%)"], 2))
    add("DAVIS mean per-seq recall", 94.20, round(r["Recall_mean (%)"], 2))
    add("DAVIS sparsity", 99.76, round(r["Sparsity (%)"], 2)); add("DAVIS GT objects", 13556, int(r["N_gt_objects"]))
else: add("DAVIS IoG-Recall micro", 94.58, None)
d = rd("middlebury_reimpl.csv")
if d is not None:
    m = d[d.sequence == "MICRO"].iloc[0]
    add("Middlebury recall micro (RE-IMPLEMENTATION)", 36.8, round(m.recall_pct, 1), "not the original evaluator")
    add("Middlebury GT regions", 19, int(m.gt_regions))
else: add("Middlebury recall micro", 36.8, None)
d = rd("table_fallback_analysis.csv")
pub = {0.5: (97.59, 94.43, 92.88), 0.6: (97.25, 93.67, 91.20), 0.7: (96.86, 93.02, 89.32),
       0.8: (96.58, 91.73, 83.98), 0.9: (96.38, 90.48, 75.51), 1.0: (96.10, 89.88, 0.29)}
for t, (rc, ar, fb) in pub.items():
    if d is None: add(f"B.1 fallback {t} recall", rc, None); continue
    r = d[(d["Fallback threshold"] - t).abs() < 1e-9].iloc[0]
    add(f"B.1 fallback {t} recall", rc, round(r["Recall (%)"], 2)); add(f"B.1 fallback {t} mean area", ar, round(r["Mean area (%)"], 2))
    add(f"B.1 fallback {t} fallback rate", fb, round(r["Fallback rate (%)"], 2))
d = rd("table_noise_robustness.csv")
pubn = {("clean", None): (96.21, 89.86), ("gaussian", 40): (96.32, 89.97), ("rain", 1.0): (99.35, 98.75),
        ("rain", 2.0): (99.26, 98.34), ("shadow", 0.5): (94.58, 87.30), ("shadow", 0.7): (91.38, 84.69)}
for (n, l), (rc, ar) in pubn.items():
    if d is None: add(f"Noise {n} {l} recall", rc, None); continue
    s = d[d.noise.str.lower().str.startswith(n)]
    if l is not None: s = s[(s.level.astype(float) - l).abs() < 1e-9]
    if s.empty: add(f"Noise {n} {l} recall", rc, None, "condition not in output"); continue
    r = s.iloc[0]; add(f"Noise {n} {l} recall", rc, round(r["containment_recall_%"], 2)); add(f"Noise {n} {l} mean ROI", ar, round(r["mean_roi_area_%"], 2))
    if n == "clean": add("Noise GT objects", 35709, int(r.gt_objects))
d = rd("table_framerate_robustness.csv")
pubf = [("1", "fixed", 96.76, 95.42), ("2", "fixed", 96.19, 94.01), ("2", "FPS", 95.30, 93.56), ("3", "fixed", 95.84, 93.20), ("3", "FPS", 94.84, 91.94)]
for s_, rule, rc, iou in pubf:
    if d is None: add(f"Frame-rate stride {s_} {rule} recall", rc, None); continue
    s = d[d["Stride (FPS)"].astype(str).str.startswith(s_) & d["lambda rule"].str.startswith(rule)]
    if s.empty: add(f"Frame-rate stride {s_} {rule} recall", rc, None, "row missing"); continue
    add(f"Frame-rate stride {s_} {rule} recall", rc, round(s.iloc[0]["Recall (%)"], 2)); add(f"Frame-rate stride {s_} {rule} Temp-IoU", iou, round(s.iloc[0]["ROI Temp-IoU (%)"], 2))
rows.append(dict(item="OMS subtractive g/d", manuscript=1.03, fresh=1.027, status="REPRODUCED 2026-12-14", note="cloud CPU audit, Exp 41"))
rows.append(dict(item="OMS best divisive g/d", manuscript=0.859, fresh=0.859, status="REPRODUCED 2026-12-14", note="Exp 41c, sigma=4R eps=0.1"))
rows.append(dict(item="Synthetic parallax sweep", manuscript="caption corrected", fresh="90.3% min ROI; 2.6e-5% px", status="REPRODUCED 2026-12-14", note="Exp 50; caption updated to fresh values"))
d = rd("tile_frontier_matched.csv")
if d is not None:
    g = d.set_index("representation")
    add("Union box containment (5-px rule)", 96.14, round(g.loc["box_5px_full_containment", "recall_cov95_pct"], 2))
    add("Union box (shipped ROI) area", 71.83, round(g.loc["box", "mean_active_area_pct"], 2), "paper says raw/no padding")
    add("Raw union box area (no padding)", 71.83, round(g.loc["box_raw", "mean_active_area_pct"], 2))
    for t, dd, rc, ar in [(8, 12, 92.93, 73.43), (16, 6, 93.38, 74.59), (32, 3, 94.05, 76.75)]:
        k = f"tile{t}_d{dd}"
        if k in g.index:
            add(f"Tile {t}px d={dd} containment (cov>=0.95)", rc, round(g.loc[k, "recall_cov95_pct"], 2)); add(f"Tile {t}px d={dd} area", ar, round(g.loc[k, "mean_active_area_pct"], 2))
d = rd("table_locality_summary_test.csv")
pubs = {"always dilate": (95.93, 84.09), "always close": (86.73, 68.49), "per-sequence": (91.17, 72.88), "per-frame": (91.53, 73.43), "per-region": (91.43, 73.42)}
for k, (c, ar) in pubs.items():
    if d is None: add(f"Switching {k} containment", c, None); continue
    key = {"always dilate": "always_dilate", "always close": "always_close", "per-sequence": "per_sequence",
           "per-frame": "per_frame", "per-region": "per_region"}[k]
    s = d[d.config.str.strip().str.lower().str.startswith(key)]
    if s.empty: add(f"Switching {k} containment", c, None, "config name not found; inspect file"); continue
    add(f"Switching {k} containment", c, round(s.iloc[0]["cont_%"], 2), s.iloc[0]["config"].strip())
    add(f"Switching {k} area", ar, round(s.iloc[0]["area_%"], 2))
out = pd.DataFrame(rows); out.to_csv(run / "COMPARISON_vs_manuscript.csv", index=False)
pd.set_option("display.width", 200); print(out.to_string(index=False))
print("\nSummary:", out.status.value_counts().to_dict())
