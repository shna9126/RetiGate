"""SAC-wired variant of RetinaCore, preserved for reference and ablation.

Documents the ``max(ds_r, ds_l) > tau`` gating branch that was measured in
Table 8 of the paper and then removed from the shipped core (v2.0). See
``retigate/core/retina.py`` for the shipped 4-stage pipeline and
``experiments/debug/probe_core_change.py --sac-gate`` for the historical
probe that produced the deletion-supporting numbers.

Mechanism (Table 8 discussion):
  Directional shift-and-subtract suppresses signal that lacks coherent
  lateral motion. On stationary scenes (KITTI 0012), objects have no
  consistent directional residual and are cancelled -- containment recall
  falls from 74.7 to 57.4 percent. On translation-dominated scenes with
  coherent ego-induced background motion (KITTI 0020), the background
  partially cancels and the ROI tightens; recall rises from 97.5 to 98.8
  percent. Directional selectivity helps exactly where motion is
  directional, and hurts where it isn't -- the regime the fallback exists
  to cover.

Aggregate impact on the three probe sequences at tau=0.10:
  micro-averaged (object-weighted, dominated by 0020): recall unchanged.
  macro-averaged (mean-of-sequences): recall drops 7.2 pp. The stage is
  removed from the shipped pipeline on that macro number.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..core.retina import RetinaCore


class SACGateVariant(RetinaCore):
    """RetinaCore with a directional-selectivity gate on ``max(ds_r, ds_l)``.

    Fast implementation: uses the identity
    ``max(ds_r, ds_l) = max(0, m_g - min(roll_r, roll_l))`` and, since tau > 0,
    ``(max(0, x) > tau) == (x > tau)``. Boundary handling is BORDER_REPLICATE
    (arguably more correct than ``np.roll`` wraparound; a ~24-pixel difference
    on 466k pixel frames).
    """

    def __init__(self, *args, tail_len: int = 15, shift_factor: float = 0.5,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.tail_len = tail_len
        self.shift_amount = max(1, int(tail_len * shift_factor))

    def process_frame(self, frame):
        out = super().process_frame(frame)
        smeared = cv2.blur(self.amacrine_state, (self.tail_len, 1))
        H, W = smeared.shape
        d = self.shift_amount
        min_roll = np.empty_like(smeared)
        min_roll[:, : W - d] = smeared[:, d:]
        min_roll[:, W - d :] = smeared[:, W - 1 : W]
        np.minimum(min_roll[:, d:], smeared[:, : W - d], out=min_roll[:, d:])
        np.minimum(min_roll[:, :d], smeared[:, 0:1], out=min_roll[:, :d])
        np.add(min_roll, self.threshold, out=min_roll)
        active_mask = out["M_Motion"] > min_roll
        out["active_mask"] = active_mask
        out["sparsity"] = float(1.0 - active_mask.sum() / active_mask.size)
        return out
