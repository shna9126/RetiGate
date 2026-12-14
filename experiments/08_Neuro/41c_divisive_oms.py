"""E1c: divisive-inhibition OMS validation on the Baccus 2008 stimulus.

Follow-up to experiments/08_Neuro/41_oms_validation.py.

Motivation (from review of E1-E5):
  Subtractive inhibition, max(0, kC - kS) = k*max(0, C - S), scales
  with contrast k, so the coherent/differential *ratio* is invariant
  to k. That is why every subtractive operator in 41_oms_validation.py
  reported ratio ~ 1.0 and failed the <0.60 gate.

  Divisive gain control, kC / (eps + omega * pool(kS)), saturates:
  under coherent motion (C ~ S) it is ~ 1/omega regardless of k, under
  differential motion (C > 0, S = 0) it grows as kC / eps. That is the
  algebraic mechanism the review flagged.

Pre-registered gate (same as 41): ratio_global_diff < 0.60 -> OMS-like.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from retigate import RetinaCore  # noqa: E402


def make_grating(H: int, W: int, period_px: int, phase_x: int) -> np.ndarray:
    x = (np.arange(W) + phase_x) % period_px
    row = ((x < period_px // 2) * 255).astype(np.uint8)
    return np.tile(row, (H, 1))


def circular_mask(H: int, W: int, cx: int, cy: int, r: int) -> np.ndarray:
    yy, xx = np.ogrid[:H, :W]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2


def compose_stimulus(H, W, period_px, centre_phase_x, surround_phase_x,
                     centre_mask):
    centre = make_grating(H, W, period_px, centre_phase_x)
    surround = make_grating(H, W, period_px, surround_phase_x)
    return np.where(centre_mask, centre, surround).astype(np.uint8)


def process_divisive(rc: RetinaCore, frame: np.ndarray,
                     sigma_s: float, eps: float,
                     omega: float | None = None) -> np.ndarray:
    """Divisive gain control on the instantaneous bipolar signal.

    Returns the ganglion field (nonneg) so the same aggregation as the
    subtractive operators applies.
    """
    if omega is None:
        omega = rc.global_weight
    img = frame.astype(np.float32) / 255.0
    m_c = cv2.sepFilter2D(img, -1, rc.m_center_k1d, rc.m_center_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(img, -1, rc.m_surround_k1d, rc.m_surround_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_bipolar = np.abs(m_c - m_s)

    if rc.amacrine_state is None:
        rc.amacrine_state = np.zeros_like(m_bipolar)
    rc.amacrine_state = (rc.amacrine_decay * m_bipolar
                         + (1.0 - rc.amacrine_decay) * rc.amacrine_state)

    surround_signal = cv2.GaussianBlur(
        m_bipolar, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s,
        borderType=cv2.BORDER_REFLECT)
    m_ganglion = m_bipolar / (eps + omega * surround_signal)
    return m_ganglion


def process_subtractive_global(rc: RetinaCore, frame: np.ndarray) -> np.ndarray:
    """The shipped v2.0 operator: subtractive with a global-mean surround."""
    img = frame.astype(np.float32) / 255.0
    m_c = cv2.sepFilter2D(img, -1, rc.m_center_k1d, rc.m_center_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(img, -1, rc.m_surround_k1d, rc.m_surround_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_bipolar = np.abs(m_c - m_s)
    if rc.amacrine_state is None:
        rc.amacrine_state = np.zeros_like(m_bipolar)
    rc.amacrine_state = (rc.amacrine_decay * m_bipolar
                         + (1.0 - rc.amacrine_decay) * rc.amacrine_state)
    inh = rc.amacrine_state + rc.global_weight * float(rc.amacrine_state.mean())
    return np.maximum(0.0, m_bipolar - inh)


def run_condition(condition: str, kind: str, sigma_s: float,
                  eps: float, omega: float,
                  H: int, W: int, period_px: int, step_px: int, centre_r: int,
                  n_frames: int, warmup: int, seed: int) -> dict:
    rng_c = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed + 12345)

    cx, cy = W // 2, H // 2
    centre_mask = circular_mask(H, W, cx, cy, centre_r)
    surround_mask = ~centre_mask

    rc = RetinaCore.golden_baseline()

    centre_g, surround_g = [], []
    phase_c = phase_s = 0
    for i in range(n_frames):
        dc = int(rng_c.choice([-step_px, +step_px]))
        if condition == "global":
            ds = dc
        elif condition == "differential":
            ds = int(rng_s.choice([-step_px, +step_px]))
        elif condition == "local":
            ds = 0
        else:
            raise ValueError(condition)
        phase_c += dc
        phase_s += ds

        frame = compose_stimulus(H, W, period_px, phase_c, phase_s, centre_mask)
        if kind == "divisive":
            m_g = process_divisive(rc, frame, sigma_s, eps, omega)
        elif kind == "shipped_subtractive":
            m_g = process_subtractive_global(rc, frame)
        else:
            raise ValueError(kind)

        if i >= warmup:
            centre_g.append(float(m_g[centre_mask].mean()))
            surround_g.append(float(m_g[surround_mask].mean()))

    return {
        "kind": kind,
        "sigma_px": sigma_s,
        "eps": eps,
        "omega": omega,
        "condition": condition,
        "mean_centre_g": float(np.mean(centre_g)),
        "mean_surround_g": float(np.mean(surround_g)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=375)
    ap.add_argument("--W", type=int, default=1242)
    ap.add_argument("--period-px", type=int, default=92)
    ap.add_argument("--step-px", type=int, default=9)
    ap.add_argument("--centre-r", type=int, default=100)
    ap.add_argument("--n-frames", type=int, default=250)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    # Divisive sweep.
    ap.add_argument("--sigma-ratios", type=str, default="0.5,1.0,2.0,4.0",
                    help="sigma_pool as multiples of centre radius.")
    ap.add_argument("--eps-values", type=str, default="1e-4,1e-3,1e-2,1e-1",
                    help="divisive stabilizer eps sweep.")
    ap.add_argument("--omegas", type=str, default="1.5",
                    help="divisive gain omega sweep.")
    args = ap.parse_args()

    sigma_ratios = [float(x) for x in args.sigma_ratios.split(",")]
    sigma_pxs = [max(1.0, s * args.centre_r) for s in sigma_ratios]
    eps_values = [float(x) for x in args.eps_values.split(",")]
    omegas = [float(x) for x in args.omegas.split(",")]
    conditions = ["global", "differential", "local"]

    rows = []

    print("\n=== Reference: shipped subtractive global ===")
    for c in conditions:
        r = run_condition(c, "shipped_subtractive", 0.0, 0.0, 0.0,
                          args.H, args.W, args.period_px, args.step_px,
                          args.centre_r, args.n_frames, args.warmup, args.seed)
        rows.append(r)
        print(f"  {c:12s} mean_centre_g={r['mean_centre_g']:.6e}")

    for omega in omegas:
        for sr, sp in zip(sigma_ratios, sigma_pxs):
            for eps in eps_values:
                print(f"\n=== Divisive omega={omega} sigma={sp:.1f}px "
                      f"(={sr}xR) eps={eps:g} ===")
                for c in conditions:
                    r = run_condition(c, "divisive", sp, eps, omega,
                                      args.H, args.W, args.period_px,
                                      args.step_px, args.centre_r,
                                      args.n_frames, args.warmup, args.seed)
                    r["sigma_ratio"] = sr
                    rows.append(r)
                    print(f"  {c:12s} mean_centre_g={r['mean_centre_g']:.6e}")

    df = pd.DataFrame(rows)

    print("\n" + "=" * 96)
    print(f"{'kind':<22s} {'sigma_px':>8s} {'sigma/R':>8s} "
          f"{'eps':>8s} {'omega':>6s} {'g/d':>8s} {'l/d':>8s} "
          f"{'PASS(<0.60)?':>13s}")
    print("=" * 96)
    verdict_rows = []
    for (kind, sig, eps, omega), sub in df.groupby(
            ["kind", "sigma_px", "eps", "omega"], sort=False):
        s = sub.set_index("condition")
        g = s.loc["global", "mean_centre_g"]
        d = s.loc["differential", "mean_centre_g"]
        l = s.loc["local", "mean_centre_g"]
        r_gd = g / d if d > 0 else float("nan")
        r_ld = l / d if d > 0 else float("nan")
        passed = r_gd < 0.60
        sr = float(sub["sigma_ratio"].iloc[0]) if "sigma_ratio" in sub else 0.0
        verdict_rows.append({
            "kind": kind, "sigma_px": sig, "sigma_ratio_R": sr,
            "eps": eps, "omega": omega,
            "ratio_global_diff": r_gd, "ratio_local_diff": r_ld,
            "pass_criterion": passed,
        })
        print(f"{kind:<22s} {sig:>8.1f} {sr:>8.2f} {eps:>8g} "
              f"{omega:>6g} {r_gd:>8.3f} {r_ld:>8.3f} {str(passed):>13s}")

    out_dir = Path("results/07_Neuro")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "table_oms_divisive_raw.csv", index=False)
    pd.DataFrame(verdict_rows).to_csv(
        out_dir / "table_oms_divisive_verdict.csv", index=False)

    any_pass = any(r["pass_criterion"] for r in verdict_rows
                   if r["kind"] == "divisive")
    print("\n" + "-" * 96)
    print(f"HEADLINE  any divisive config passes g/d < 0.60 ? "
          f"{'YES' if any_pass else 'NO'}")
    print(f"Saved -> {out_dir / 'table_oms_divisive_verdict.csv'}")


if __name__ == "__main__":
    main()
