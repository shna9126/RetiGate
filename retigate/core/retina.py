#!/usr/bin/env python3
import cv2
import numpy as np


class RetinaCore:
    """Bio-inspired motion-saliency pre-filter.

    Stamp ``CORE_VERSION`` into every CSV and log header so numbers from
    different core generations can never be silently mixed.
    """

    # Bumped on any change that affects M_Motion / active_mask / ROIs.
    # v1.1-perf: separable-Gaussian DoG (bit-identical to v1).
    # v2.0:      SAC directional-tail stage deleted (Table 8: mean-of-seq
    #            recall -7.2 pp when wired in). Shipped pipeline is now
    #            DoG + leaky IIR + global inhibition + ROI extraction.
    #            State-warp (A2) remains as an opt-in ablation flag.
    CORE_VERSION = "v2.0"

    def __init__(self, 
                 amacrine_decay=0.1, 
                 global_weight=1.5, 
                 threshold=0.10,
                 use_vos=False,
                 use_global_inh=True, 
                 state_warp=False):
        
        self.amacrine_decay = amacrine_decay
        self.global_weight = global_weight
        self.threshold = threshold
        self.use_vos = use_vos
        self.use_global_inh = use_global_inh
        # Ablation flag (A2): warp amacrine_state by H_{prev->curr} before the
        # leaky update. Dominated by baseline on the (area, recall) frontier;
        # kept for the ego-motion ablation row (PH5z Rev1 question).
        # Requires use_vos=True to have any effect.
        self.state_warp = state_warp
        
        self.amacrine_state = None
        self.prev_gray = None
        
        # VOS (Vestibulo-Ocular Stabilization) components
        self.orb = cv2.ORB_create(nfeatures=500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev_kps = None
        self.prev_des = None

        # 1D kernels drive the hot path via sepFilter2D; 2D outer products are
        # kept so external callers passing them to filter2D still work.
        self.m_center_k1d = cv2.getGaussianKernel(9, 1.5)
        self.m_surround_k1d = cv2.getGaussianKernel(21, 4.0)
        self.m_center_k = self.m_center_k1d @ self.m_center_k1d.T
        self.m_surround_k = self.m_surround_k1d @ self.m_surround_k1d.T

    @classmethod
    def golden_baseline(cls, use_vos=False):
        """Single source of truth for canonical parameters (paper Table 1).

        Defaults reflect the shipped configuration: VOS off (dead work under
        ``state_warp=False``), tau=0.10 (paper Table 1). Pass ``use_vos=True``
        together with ``state_warp=True`` on the returned instance to run the
        ego-motion-compensated ablation.
        """
        return cls(amacrine_decay=0.1, global_weight=1.5, threshold=0.10,
                   use_vos=use_vos)

    def stamp(self) -> dict:
        """Provenance dict to write into every CSV / log header.

        ``vos_active`` is derived: it reflects whether _vos_estimate_H is
        actually called by process_frame, i.e. ``use_vos AND state_warp``.
        A caller that sets ``use_vos=True`` alone will see this as False,
        avoiding the class of confusion that produced I-3 (tau=0.05 silent
        contamination).
        """
        return {
            "core_version": self.CORE_VERSION,
            "tau": self.threshold,
            "amacrine_decay": self.amacrine_decay,
            "global_weight": self.global_weight,
            "use_vos": self.use_vos,
            "state_warp": self.state_warp,
            "vos_active": bool(self.use_vos and self.state_warp),
            "use_global_inh": self.use_global_inh,
        }

    def reset_memory(self):
        self.amacrine_state = None
        self.prev_gray = None
        self.prev_kps, self.prev_des = None, None

    def _make_gaussian_kernel(self, size, sigma):
        k = cv2.getGaussianKernel(size, sigma)
        return k @ k.T

    def _vos_stabilize(self, gray):
        if self.prev_gray is None:
            kps, des = self.orb.detectAndCompute(gray, None)
            self.prev_kps, self.prev_des = kps, des
            return gray
        
        kps, des = self.orb.detectAndCompute(gray, None)
        stabilized = gray  # default: no stabilization
        
        if (self.prev_des is not None and des is not None 
                and len(self.prev_des) >= 4 and len(des) >= 4):
            matches = self.matcher.match(self.prev_des, des)
            if len(matches) > 10:
                src_pts = np.float32(
                    [self.prev_kps[m.queryIdx].pt for m in matches]
                ).reshape(-1, 1, 2)
                dst_pts = np.float32(
                    [kps[m.trainIdx].pt for m in matches]
                ).reshape(-1, 1, 2)
                H, mask = cv2.findHomography(
                    dst_pts, src_pts, cv2.RANSAC, 5.0
                )
                if H is not None:
                    stabilized = cv2.warpPerspective(
                        gray, H, 
                        (gray.shape[1], gray.shape[0]),
                        borderMode=cv2.BORDER_REPLICATE
                    )
        
        # ALWAYS update reference — this was the bug
        self.prev_kps, self.prev_des = kps, des
        return stabilized

    def _vos_estimate_H(self, gray):
        """Estimate homography H mapping previous frame -> current frame.

        Returns None on the first frame or when RANSAC cannot find a fit.
        Also updates ``prev_kps`` / ``prev_des`` so a single call per frame
        keeps the reference in step. Used by ``process_frame`` (Option A,
        matching paper §3.3). Does NOT warp the current frame.
        """
        kps, des = self.orb.detectAndCompute(gray, None)
        H = None
        if (self.prev_des is not None and des is not None
                and len(self.prev_des) >= 4 and len(des) >= 4):
            matches = self.matcher.match(self.prev_des, des)
            if len(matches) > 10:
                # src = previous frame keypoints, dst = current frame keypoints.
                src_pts = np.float32(
                    [self.prev_kps[m.queryIdx].pt for m in matches]
                ).reshape(-1, 1, 2)
                dst_pts = np.float32(
                    [kps[m.trainIdx].pt for m in matches]
                ).reshape(-1, 1, 2)
                # findHomography(src, dst) returns H with H @ src ≈ dst,
                # i.e. prev -> curr — the direction the state needs.
                H, _mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        self.prev_kps, self.prev_des = kps, des
        return H

    def process_frame(self, frame):
        # --- SHAPE GUARD ---
        # If the frame resolution changes (e.g., sequence jump), reset memory
        if self.prev_gray is not None:
            if frame.shape != self.prev_gray.shape:
                self.reset_memory()

        # Stage 0: VOS. Skip when state_warp is off; the H is only consumed
        # by the state warp, so estimating it is dead ORB+RANSAC work
        # (~15 ms on Windows CPU) with no other user.
        H_vos = self._vos_estimate_H(frame) if (self.use_vos and self.state_warp) else None
        img = frame.astype(np.float32) / 255.0

        # Stage 1: Spatial DoG filtering (separable; bit-identical to filter2D
        # with the 2D outer-product kernel, ~15x fewer taps)
        m_c = cv2.sepFilter2D(img, -1, self.m_center_k1d, self.m_center_k1d,
                              borderType=cv2.BORDER_REFLECT)
        m_s = cv2.sepFilter2D(img, -1, self.m_surround_k1d, self.m_surround_k1d,
                              borderType=cv2.BORDER_REFLECT)
        m_bipolar = np.abs(m_c - m_s)

        # Stage 2: Warp amacrine_state into current-frame coords, then
        # leaky-integrate. Border fill uses the state mean so newly-visible
        # pixels do not read as "no memory" (which would manufacture false
        # activity at the leading edge).
        if self.amacrine_state is None:
            self.amacrine_state = np.zeros_like(m_bipolar)
        elif self.state_warp and H_vos is not None:
            fill = float(self.amacrine_state.mean())
            self.amacrine_state = cv2.warpPerspective(
                self.amacrine_state, H_vos,
                (self.amacrine_state.shape[1], self.amacrine_state.shape[0]),
                borderMode=cv2.BORDER_CONSTANT, borderValue=fill,
            )
        self.amacrine_state = (self.amacrine_decay * m_bipolar + 
                              (1 - self.amacrine_decay) * self.amacrine_state)

        # Stage 3: Global inhibition
        inhibition = (self.amacrine_state + self.global_weight * np.mean(self.amacrine_state)) if self.use_global_inh else self.amacrine_state
        m_ganglion = np.maximum(0.0, m_bipolar - inhibition)

        # (Stage 4 SAC directional tail removed in v2.0; see
        # retigate/variants/sac_gate.py for the deletion-supporting variant.)
        active_mask = m_ganglion > self.threshold
        self.prev_gray = frame

        return {
            'M_Motion': m_ganglion,
            'sparsity': 1.0 - (np.sum(active_mask) / active_mask.size),
            'active_mask': active_mask
        }
    

    def get_roi_clusters(self, out: dict, pad: int = 40,
                         frame_shape: tuple = None,
                         max_area_frac: float = 0.10,
                         max_clusters: int = 5,
                         margin: float = 0.10) -> list:
        """
        Return up to max_clusters tight ROI boxes,
        one per independent motion cluster.

        Unlike get_roi_bbox (single bounding box of ALL motion),
        this returns separate boxes per cluster —
        avoiding the "pedestrian left + car right = 100% frame"
        problem of single-box gating.

        Defaults match ``get_roi_bbox`` (pad=40, max_area_frac=0.10,
        margin=0.10) so per-crop geometry is apples-to-apples across
        the two gating APIs.

        Fallback: if all clusters exceed max_area_frac,
        use the smallest oversized cluster rather than
        returning empty (same safety logic as get_roi_bbox).
        """
        import cv2

        mask   = out['active_mask'].astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (35, 35)
        )
        dilated   = cv2.dilate(mask, kernel, iterations=1)
        contours, _ = cv2.findContours(
            dilated,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        H_f, W_f = (frame_shape[:2] if frame_shape is not None
                    else out['active_mask'].shape[:2])
        area_limit = max_area_frac * H_f * W_f

        clusters      = []   # valid clusters
        skipped_large = []   # too big but not deleted

        for c in contours:
            a = cv2.contourArea(c)
            if a <= 200:
                continue   # noise — ignore

            x, y, w, h = cv2.boundingRect(c)

            if frame_shape is not None:
                H, W = frame_shape[:2]
                dx = int(w * margin)
                dy = int(h * margin)
                x1 = max(0, x - pad - dx)
                y1 = max(0, y - pad - dy)
                x2 = min(W, x + w + pad + dx)
                y2 = min(H, y + h + pad + dy)
            else:
                x1, y1, x2, y2 = x, y, x + w, y + h

            if a > area_limit:
                # Don't delete — track for fallback
                skipped_large.append((a, x1, y1, x2, y2))
            else:
                clusters.append((a, x1, y1, x2, y2))

        # Safety fallback — mirrors get_roi_bbox logic
        # If nothing survives filtering, use smallest large cluster
        # This prevents silent misses of large nearby objects
        if not clusters and skipped_large:
            skipped_large.sort(key=lambda x: x[0])  # smallest first
            clusters = [skipped_large[0]]

        # Sort by area descending, keep top N
        clusters.sort(key=lambda x: x[0], reverse=True)
        clusters = clusters[:max_clusters]

        return [(x1, y1, x2, y2)
                for _, x1, y1, x2, y2 in clusters]

    def get_roi_bbox(self, out: dict, pad: int = 40,
                     frame_shape: tuple = None,
                     max_area_frac: float = 0.10,
                     margin: float = 0.10) -> tuple:
        """Convenience wrapper: return only the (x1,y1,x2,y2) bbox.

        See ``get_roi_bbox_with_diag`` for the version that also returns the
        fallback-hit rate, contour count, and largest-contour area fraction.
        """
        bbox, _ = self.get_roi_bbox_with_diag(
            out, pad=pad, frame_shape=frame_shape,
            max_area_frac=max_area_frac, margin=margin,
        )
        return bbox

    def get_roi_bbox_with_diag(self, out: dict, pad: int = 40,
                               frame_shape: tuple = None,
                               max_area_frac: float = 0.10,
                               margin: float = 0.10) -> tuple:
        """Return ``(bbox, diag)`` where diag reports how the ROI was formed.

        Fields in ``diag``:
          ``fallback_hit``: True iff every contour above the noise floor
              exceeded ``max_area_frac`` and the smallest-oversized cluster
              was used; the shipped ROI is then close to the whole frame.
          ``n_contours``: total contours found post-dilation.
          ``n_contours_valid``: contours passing (200 < area <= max_area_frac).
          ``largest_contour_area_frac``: max contour area / frame area (0 if none).
          ``mask_active_frac``: pre-dilation active-pixel fraction.

        Instrumenting this lets downstream scripts distinguish
        "scene is genuinely active" (large ROI, no fallback) from
        "estimator gave up" (fallback branch), which read the same
        under a naive median-area report.
        """
        mask_bool = out['active_mask']
        mask = mask_bool.astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
        dilated = cv2.dilate(mask, kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)

        H_f, W_f = (frame_shape[:2] if frame_shape is not None
                    else mask_bool.shape[:2])
        frame_area = float(H_f * W_f)
        area_limit = max_area_frac * frame_area

        areas = [cv2.contourArea(c) for c in contours]
        largest_frac = (max(areas) / frame_area) if areas else 0.0
        n_valid = sum(1 for a in areas if 200 < a <= area_limit)
        mask_active_frac = float(mask_bool.sum()) / frame_area

        rects = []
        for c, a in zip(contours, areas):
            if a > 200 and a <= area_limit:
                rects.append(cv2.boundingRect(c))

        fallback_hit = False
        if not rects:
            all_valid = sorted(
                [(a, cv2.boundingRect(c)) for c, a in zip(contours, areas)
                 if a > 200]
            )
            if not all_valid:
                diag = {
                    'fallback_hit': False,
                    'n_contours': len(contours),
                    'n_contours_valid': 0,
                    'largest_contour_area_frac': largest_frac,
                    'mask_active_frac': mask_active_frac,
                }
                return None, diag
            rects = [all_valid[0][1]]
            fallback_hit = True

        x1 = min(b[0] for b in rects)
        y1 = min(b[1] for b in rects)
        x2 = max(b[0]+b[2] for b in rects)
        y2 = max(b[1]+b[3] for b in rects)
        if frame_shape is not None:
            H, W = frame_shape[:2]
            w = x2 - x1
            h = y2 - y1
            dx = int(w * margin)
            dy = int(h * margin)
            x1 = max(0, x1 - pad - dx)
            y1 = max(0, y1 - pad - dy)
            x2 = min(W, x2 + pad + dx)
            y2 = min(H, y2 + pad + dy)

        diag = {
            'fallback_hit': fallback_hit,
            'n_contours': len(contours),
            'n_contours_valid': n_valid,
            'largest_contour_area_frac': largest_frac,
            'mask_active_frac': mask_active_frac,
        }
        return (x1, y1, x2, y2), diag