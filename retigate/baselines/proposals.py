#!/usr/bin/env python3
"""
Training-free region-proposal baselines: EdgeBoxes and Selective Search.

Added for WACV Round-2 rebuttal (Rev. xqjg / 1UWF): the reviewers asked for
comparisons against classical, non-learned proposal methods that, unlike
motion gating, naturally handle stationary objects. Both methods here are
appearance-based (intra-frame) and require no training data, making them the
fairest non-learned counterpart to RetiGate's temporal gating.

Each proposer exposes the same two views used to compare against RetiGate:
  - propose(img)      -> list[(x1,y1,x2,y2)] top-K proposals (proposal-set view)
  - gating_box(img)   -> (x1,y1,x2,y2) union of top-K proposals (single-box view)

The single-box view is the apples-to-apples comparison to RetiGate.get_roi_bbox
(one crop fed to the detector); the proposal-set view reports the standard
proposal recall of Hosang et al. [14].
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Structured-edge model required by EdgeBoxes (downloaded to models/ximgproc/).
_DEFAULT_SED_MODEL = Path(__file__).resolve().parents[2] / "models" / "ximgproc" / "model.yml.gz"


def _union_box(boxes):
    """Union bounding box of a list of (x1,y1,x2,y2). None if empty."""
    if not boxes:
        return None
    xs1 = min(b[0] for b in boxes)
    ys1 = min(b[1] for b in boxes)
    xs2 = max(b[2] for b in boxes)
    ys2 = max(b[3] for b in boxes)
    return (int(xs1), int(ys1), int(xs2), int(ys2))


class EdgeBoxesProposer:
    """OpenCV EdgeBoxes [Zitnick & Dollar, ECCV 2014] region proposals."""

    def __init__(self, max_boxes: int = 30, model_path: str | Path | None = None):
        model_path = Path(model_path) if model_path else _DEFAULT_SED_MODEL
        if not model_path.exists():
            raise FileNotFoundError(
                f"EdgeBoxes structured-edge model not found at {model_path}. "
                "Download opencv_extra testdata/cv/ximgproc/model.yml.gz."
            )
        self.sed = cv2.ximgproc.createStructuredEdgeDetection(str(model_path))
        self.eb = cv2.ximgproc.createEdgeBoxes()
        self.eb.setMaxBoxes(max_boxes)

    def propose(self, img: np.ndarray) -> list[tuple]:
        """Return top-K proposals as (x1,y1,x2,y2) in full-frame coords."""
        if img.ndim == 2:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rgb = rgb.astype(np.float32) / 255.0
        edges = self.sed.detectEdges(rgb)
        orient = self.sed.computeOrientation(edges)
        edges_nms = self.sed.edgesNms(edges, orient)
        boxes, _ = self.eb.getBoundingBoxes(edges_nms, orient)
        out = []
        if boxes is not None:
            for (x, y, w, h) in boxes:
                out.append((int(x), int(y), int(x + w), int(y + h)))
        return out

    def gating_box(self, img: np.ndarray) -> tuple | None:
        return _union_box(self.propose(img))


class SelectiveSearchProposer:
    """OpenCV Selective Search [Uijlings et al., IJCV 2013] region proposals."""

    def __init__(self, max_boxes: int = 30, fast: bool = True):
        self.max_boxes = max_boxes
        self.fast = fast
        self.ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()

    def propose(self, img: np.ndarray) -> list[tuple]:
        if img.ndim == 2:
            bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            bgr = img
        self.ss.setBaseImage(bgr)
        if self.fast:
            self.ss.switchToSelectiveSearchFast()
        else:
            self.ss.switchToSelectiveSearchQuality()
        rects = self.ss.process()
        out = []
        for (x, y, w, h) in rects[: self.max_boxes]:
            out.append((int(x), int(y), int(x + w), int(y + h)))
        return out

    def gating_box(self, img: np.ndarray) -> tuple | None:
        return _union_box(self.propose(img))
