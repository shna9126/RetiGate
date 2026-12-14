#!/usr/bin/env python3
"""
VOS-stabilized wrappers for classical motion baselines.

WACV Round-2 (Rev. PH5z major weakness: "the comparison to motion baselines is
not fully fair. RetiGate uses ORB/RANSAC ego-motion compensation, but the
classical baselines do not receive the same stabilization. A stronger baseline
such as homography-compensated frame difference, homography-compensated MOG2,
or stabilized DoG plus temporal filtering is necessary.").

VOSStabilizer replicates RetinaCore's ORB+RANSAC homography stabilization
(identical parameters) so every baseline is fed the same ego-motion-cancelled
frame that RetiGate sees. StabilizedBaseline wraps any object exposing
process_frame(gray)->{'active_mask',...} and stabilizes its input.
"""
from __future__ import annotations

import cv2
import numpy as np


class VOSStabilizer:
    """ORB + RANSAC homography ego-motion cancellation.

    Mirrors RetinaCore._vos_stabilize: warps the current grayscale frame to
    align with the previous frame's feature geometry. Aborts to the unwarped
    frame when fewer than the minimum matches are found (same safety fallback).
    """

    def __init__(self, nfeatures: int = 500, min_matches: int = 10):
        self.orb = cv2.ORB_create(nfeatures=nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.min_matches = min_matches
        self.prev_kps = None
        self.prev_des = None

    def reset(self):
        self.prev_kps, self.prev_des = None, None

    def stabilize(self, gray: np.ndarray) -> np.ndarray:
        kps, des = self.orb.detectAndCompute(gray, None)
        stabilized = gray
        if (self.prev_des is not None and des is not None
                and len(self.prev_des) >= 4 and len(des) >= 4):
            matches = self.matcher.match(self.prev_des, des)
            if len(matches) > self.min_matches:
                src = np.float32([self.prev_kps[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                dst = np.float32([kps[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                H, _ = cv2.findHomography(dst, src, cv2.RANSAC, 5.0)
                if H is not None:
                    stabilized = cv2.warpPerspective(
                        gray, H, (gray.shape[1], gray.shape[0]),
                        borderMode=cv2.BORDER_REPLICATE)
        self.prev_kps, self.prev_des = kps, des
        return stabilized


class StabilizedBaseline:
    """Wrap a baseline with VOS ego-motion compensation on its input frame."""

    def __init__(self, base):
        self.base = base
        self.vos = VOSStabilizer()

    def reset(self):
        self.vos.reset()
        if hasattr(self.base, "prev_gray"):
            self.base.prev_gray = None

    def process_frame(self, gray: np.ndarray) -> dict:
        stab = self.vos.stabilize(gray)
        return self.base.process_frame(stab)


class DoGTemporalBaseline:
    """Stabilized DoG + leaky temporal filtering (RetiGate without the SAC tail
    / global-inhibition), i.e. the 'stabilized DoG plus temporal filtering'
    baseline Rev. PH5z requested. Kept deliberately minimal for a fair ablation
    of what the retinal-specific stages add over generic stabilized filtering.
    """

    def __init__(self, sigma_c: float = 1.5, sigma_s: float = 4.0,
                 decay: float = 0.1, threshold: float = 0.1):
        self.kc = self._k(9, sigma_c)
        self.ks = self._k(21, sigma_s)
        self.decay = decay
        self.threshold = threshold
        self.state = None

    @staticmethod
    def _k(size, sigma):
        k = cv2.getGaussianKernel(size, sigma)
        return k @ k.T

    def reset(self):
        self.state = None

    def process_frame(self, gray: np.ndarray) -> dict:
        img = gray.astype(np.float32) / 255.0
        mc = cv2.filter2D(img, -1, self.kc, borderType=cv2.BORDER_REFLECT)
        ms = cv2.filter2D(img, -1, self.ks, borderType=cv2.BORDER_REFLECT)
        bip = np.abs(mc - ms)
        if self.state is None:
            self.state = np.zeros_like(bip)
        self.state = self.decay * bip + (1 - self.decay) * self.state
        out = np.maximum(0.0, bip - self.state)
        active = out > self.threshold
        return {"active_mask": active,
                "sparsity": 1.0 - active.sum() / active.size}
