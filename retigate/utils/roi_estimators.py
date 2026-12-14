from __future__ import annotations

import cv2
import numpy as np


def _filter_small_components(mask_u8: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 1:
        return mask_u8
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask_u8 > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask_u8, dtype=np.uint8)
    for li in range(1, n):
        if int(stats[li, cv2.CC_STAT_AREA]) >= min_px:
            keep[labels == li] = 1
    return keep


def roi_from_active_mask(
    active_mask: np.ndarray,
    frame_shape: tuple,
    mode: str = "current",
    dilation: int = 35,
    pad: int = 40,
    max_area_frac: float = 0.10,
    pre_min_component_px: int = 0,
    post_min_component_px: int = 200,
    q_low: float = 5.0,
    q_high: float = 95.0,
    top_k: int = 3,
):
    """ROI estimator variants over an active mask.

    Modes:
    - current: union extent over all accepted components (legacy behavior)
    - largest: use the largest accepted component only
    - percentile: percentile box over accepted dilated mask pixels
    - topk_union: union of k largest accepted components
    """
    if mode not in {"current", "largest", "percentile", "topk_union"}:
        raise ValueError(f"Unknown roi mode: {mode}")

    h, w = frame_shape[:2]
    base = (active_mask.astype(np.uint8) > 0).astype(np.uint8)
    base = _filter_small_components(base, pre_min_component_px)

    if dilation > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (dilation, dilation))
        dil = cv2.dilate(base * 255, k, iterations=1)
    else:
        dil = base * 255

    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lim = max_area_frac * h * w
    comps = []
    oversized = []
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area <= post_min_component_px:
            continue
        rect = cv2.boundingRect(c)
        entry = (area, rect)
        if area <= lim:
            comps.append(entry)
        else:
            oversized.append(entry)

    if not comps:
        if not oversized:
            return None
        # Legacy fallback: keep the smallest oversized component.
        comps = [sorted(oversized, key=lambda x: x[0])[0]]

    comps = sorted(comps, key=lambda x: x[0], reverse=True)

    def rect_to_box(rect):
        x, y, bw, bh = rect
        return (
            max(0, x - pad),
            max(0, y - pad),
            min(w, x + bw + pad),
            min(h, y + bh + pad),
        )

    if mode == "largest":
        return rect_to_box(comps[0][1])

    if mode == "topk_union":
        use = comps[: max(1, top_k)]
        xs1, ys1, xs2, ys2 = [], [], [], []
        for _, r in use:
            x1, y1, x2, y2 = rect_to_box(r)
            xs1.append(x1)
            ys1.append(y1)
            xs2.append(x2)
            ys2.append(y2)
        return (min(xs1), min(ys1), max(xs2), max(ys2))

    if mode == "percentile":
        keep = np.zeros((h, w), dtype=np.uint8)
        for _, r in comps:
            x, y, bw, bh = r
            keep[y:y + bh, x:x + bw] = 1
        ys, xs = np.where((dil > 0) & (keep > 0))
        if xs.size == 0:
            return rect_to_box(comps[0][1])
        x1 = int(np.floor(np.percentile(xs, q_low)))
        x2 = int(np.ceil(np.percentile(xs, q_high)))
        y1 = int(np.floor(np.percentile(ys, q_low)))
        y2 = int(np.ceil(np.percentile(ys, q_high)))
        if x2 <= x1:
            x2 = min(w - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(h - 1, y1 + 1)
        return (max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad))

    # mode == current
    xs1, ys1, xs2, ys2 = [], [], [], []
    for _, r in comps:
        x1, y1, x2, y2 = rect_to_box(r)
        xs1.append(x1)
        ys1.append(y1)
        xs2.append(x2)
        ys2.append(y2)
    return (min(xs1), min(ys1), max(xs2), max(ys2))
