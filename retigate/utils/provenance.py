"""Shared provenance + aggregation helpers for the group-B re-run campaign.

Every group-B result CSV should:
  * carry a ``# ...`` provenance header line with ``RetinaCore.stamp()``,
    git hash, sequence, timing device, and imgsz;
  * report both micro (object-weighted) and macro (mean-of-sequences)
    recall alongside per-sequence rows;
  * expose ROI-formation diagnostics (``fallback_hit_rate``,
    ``area_frac_p95``, ``median_n_contours``) so a reader can distinguish
    "scene is genuinely active" from "estimator gave up".

This module encapsulates those habits so a caller writes them once, not
five times per script.
"""
from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from statistics import median
from typing import Iterable, TextIO

import numpy as np


def git_hash(repo_root: Path | str) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root), stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "nogit"


def write_provenance_header(fp: TextIO, stamp: dict,
                            extra: dict | None = None) -> None:
    """Write a single ``# key1=val1, key2=val2, ...`` line to fp."""
    row = dict(stamp)
    if extra:
        row.update(extra)
    fp.write("# " + ", ".join(f"{k}={v}" for k, v in row.items()) + "\n")


def write_stamped_csv(path: Path, stamp: dict, extra: dict | None,
                      rows: list[dict]) -> None:
    """Write ``rows`` to ``path`` prefixed with a provenance header."""
    if not rows:
        raise ValueError(f"no rows to write for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        write_provenance_header(f, stamp, extra)
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def micro_macro_recall(rows: Iterable[dict],
                       recall_field: str = "recall_full",
                       gt_field: str = "n_gt") -> tuple[float, float]:
    """Return ``(micro, macro)`` recall from per-sequence rows.

    micro = sum(recall_i * n_gt_i) / sum(n_gt_i)  -- object-weighted
    macro = mean(recall_i)                        -- sequence-weighted
    """
    rows = list(rows)
    if not rows:
        return float("nan"), float("nan")
    total_gt = sum(r[gt_field] for r in rows)
    if total_gt <= 0:
        return float("nan"), float("nan")
    micro = sum(r[recall_field] * r[gt_field] for r in rows) / total_gt
    macro = float(np.mean([r[recall_field] for r in rows]))
    return micro, macro


class SequenceProbe:
    """Accumulates per-frame gate diagnostics for one sequence.

    Wrap around ``retina.process_frame + get_roi_bbox_with_diag`` in a
    frame loop; call ``.summary()`` at the end to get a row with:
    n_frames, median_area_pct, area_p95, median_sparsity, recall_full,
    n_gt, fallback_hit_rate, median_n_contours, gate_med_ms.
    """

    def __init__(self, seq: str, margin_px: int = 5):
        self.seq = seq
        self.margin_px = margin_px
        self.areas: list[float] = []
        self.sparsities: list[float] = []
        self.gate_ms: list[float] = []
        self.n_contours: list[int] = []
        self.largest_frac: list[float] = []
        self.fallback_hits = 0
        self.n_bbox_frames = 0
        self.contained_full = 0
        self.n_gt = 0

    def observe(self, out: dict, bbox, diag: dict,
                gate_ms: float, gt_boxes: list[tuple], frame_shape):
        H, W = frame_shape[:2]
        area = 0.0
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            area = (x2 - x1) * (y2 - y1) / (H * W)
            self.n_bbox_frames += 1
        if diag.get("fallback_hit"):
            self.fallback_hits += 1
        self.areas.append(area)
        self.sparsities.append(float(out["sparsity"]))
        self.gate_ms.append(gate_ms)
        self.n_contours.append(int(diag.get("n_contours", 0)))
        self.largest_frac.append(float(diag.get("largest_contour_area_frac", 0.0)))

        m = self.margin_px
        for gx1, gy1, gx2, gy2 in gt_boxes:
            self.n_gt += 1
            if bbox is None:
                continue
            if (gx1 >= bbox[0] - m and gy1 >= bbox[1] - m
                    and gx2 <= bbox[2] + m and gy2 <= bbox[3] + m):
                self.contained_full += 1

    def summary(self) -> dict:
        return {
            "seq": self.seq,
            "n_frames": len(self.areas),
            "median_area_pct": 100.0 * median(self.areas) if self.areas else float("nan"),
            "mean_area_pct": 100.0 * float(np.mean(self.areas)) if self.areas else float("nan"),
            "area_frac_p95_pct": 100.0 * float(np.percentile(self.areas, 95)) if self.areas else float("nan"),
            "median_sparsity": median(self.sparsities) if self.sparsities else float("nan"),
            "recall_full": (self.contained_full / self.n_gt) if self.n_gt else float("nan"),
            "n_gt": self.n_gt,
            "fallback_hit_rate": (self.fallback_hits / self.n_bbox_frames) if self.n_bbox_frames else 0.0,
            "n_bbox_frames": self.n_bbox_frames,
            "median_n_contours": float(median(self.n_contours)) if self.n_contours else 0.0,
            "median_largest_frac_pct": 100.0 * median(self.largest_frac) if self.largest_frac else 0.0,
            "median_gate_ms": median(self.gate_ms) if self.gate_ms else float("nan"),
            "mean_gate_ms": float(np.mean(self.gate_ms)) if self.gate_ms else float("nan"),
        }
