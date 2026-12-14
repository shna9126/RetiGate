"""E1 - OMS validation across three surround operators.

Reference: Baccus SA, Olveczky BP, Manu M, Meister M (2008). A retinal circuit
that computes object motion. J Neurosci 28(27):6807-6817.

We compare three surround-inhibition operators on the Baccus 2008 stimulus:

  A. global      -- omega * mean(state)                (v2.0 shipped)
  B. local_state -- omega * GaussianBlur(state, sigma) (naive local pool)
  C. local_rect  -- omega * GaussianBlur(m_bipolar, sigma)
                    -- Baccus structure: rectify first, then pool locally.

Only operator C is expected to distinguish global from differential motion,
because the pooling happens over the rectified instantaneous bipolar output
before temporal integration destroys the coincidence information.

Pre-registered gate for a variant to count as "OMS-like":
  ratio_global_diff = mean(centre_M_Motion | global) /
                      mean(centre_M_Motion | differential) < 0.60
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
from retigate.utils.provenance import git_hash  # noqa: E402


def make_grating(H: int, W: int, period_px: int, phase_x: int) -> np.ndarray:
    x = (np.arange(W) + phase_x) % period_px
    row = ((x < period_px // 2) * 255).astype(np.uint8)
    return np.tile(row, (H, 1))


def circular_mask(H: int, W: int, cx: int, cy: int, r: int) -> np.ndarray:
    yy, xx = np.ogrid[:H, :W]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= r ** 2


def compose_stimulus(H, W, period_px, centre_phase_x, surround_phase_x, centre_mask):
    centre = make_grating(H, W, period_px, centre_phase_x)
    surround = make_grating(H, W, period_px, surround_phase_x)
    return np.where(centre_mask, centre, surround).astype(np.uint8)


def process_frame_variant(rc: RetinaCore, frame: np.ndarray,
                          operator: str, sigma_s: float) -> dict:
    """Reimplement RetinaCore.process_frame with a swappable surround operator."""
    img = frame.astype(np.float32) / 255.0
    m_c = cv2.sepFilter2D(img, -1, rc.m_center_k1d, rc.m_center_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_s = cv2.sepFilter2D(img, -1, rc.m_surround_k1d, rc.m_surround_k1d,
                          borderType=cv2.BORDER_REFLECT)
    m_bipolar = np.abs(m_c - m_s)

    if rc.amacrine_state is None:
        rc.amacrine_state = np.zeros_like(m_bipolar)
    rc.amacrine_state = (rc.amacrine_decay * m_bipolar +
                         (1.0 - rc.amacrine_decay) * rc.amacrine_state)

    if operator == "global":
        surround_signal = float(np.mean(rc.amacrine_state))
        inhibition = rc.amacrine_state + rc.global_weight * surround_signal
    elif operator == "local_state":
        surround_signal = cv2.GaussianBlur(rc.amacrine_state, (0, 0),
                                           sigmaX=sigma_s, sigmaY=sigma_s,
                                           borderType=cv2.BORDER_REFLECT)
        inhibition = rc.amacrine_state + rc.global_weight * surround_signal
    elif operator == "local_rect":
        surround_signal = cv2.GaussianBlur(m_bipolar, (0, 0),
                                           sigmaX=sigma_s, sigmaY=sigma_s,
                                           borderType=cv2.BORDER_REFLECT)
        inhibition = rc.amacrine_state + rc.global_weight * surround_signal
    elif operator == "none":
        inhibition = rc.amacrine_state
    else:
        raise ValueError(operator)

    m_ganglion = np.maximum(0.0, m_bipolar - inhibition)
    active_mask = m_ganglion > rc.threshold
    return {"M_Motion": m_ganglion, "active_mask": active_mask}


def run_condition(condition, operator, sigma_s,
                  H, W, period_px, step_px, centre_r,
                  n_frames, warmup, seed):
    rng_c = np.random.default_rng(seed)
    rng_s = np.random.default_rng(seed + 12345)

    cx, cy = W // 2, H // 2
    centre_mask = circular_mask(H, W, cx, cy, centre_r)
    surround_mask = ~centre_mask

    rc = RetinaCore.golden_baseline()

    centre_g = []
    centre_active = []
    surround_g = []
    phase_c = 0
    phase_s = 0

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
        out = process_frame_variant(rc, frame, operator, sigma_s)
        m_g = out["M_Motion"]
        active = out["active_mask"]

        if i >= warmup:
            centre_g.append(float(m_g[centre_mask].mean()))
            centre_active.append(float(active[centre_mask].mean()))
            surround_g.append(float(m_g[surround_mask].mean()))

    return {
        "operator": operator,
        "sigma_s": sigma_s,
        "condition": condition,
        "mean_centre_ganglion": float(np.mean(centre_g)),
        "mean_centre_active_frac": float(np.mean(centre_active)),
        "mean_surround_ganglion": float(np.mean(surround_g)),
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
    args = ap.parse_args()

    sigma_grid = [0.5, 1.0, 2.0, 4.0]
    sigma_pxs = [max(1.0, s * args.centre_r) for s in sigma_grid]

    conditions = ["global", "differential", "local"]
    rows = []

    print("\n=== Operator A: global (v2.0 shipped) ===")
    for c in conditions:
        r = run_condition(c, "global", 0.0,
                          args.H, args.W, args.period_px, args.step_px,
                          args.centre_r, args.n_frames, args.warmup, args.seed)
        rows.append(r)
        print(f"  {c:12s} mean_centre_g={r['mean_centre_ganglion']:.6f}")

    for op in ["local_state", "local_rect"]:
        for s_ratio, s_px in zip(sigma_grid, sigma_pxs):
            print(f"\n=== Operator {op}, sigma_s={s_px:.1f}px "
                  f"(= {s_ratio:.1f} x centre_r) ===")
            for c in conditions:
                r = run_condition(c, op, s_px,
                                  args.H, args.W, args.period_px, args.step_px,
                                  args.centre_r, args.n_frames, args.warmup, args.seed)
                r["sigma_ratio"] = s_ratio
                rows.append(r)
                print(f"  {c:12s} mean_centre_g={r['mean_centre_ganglion']:.6f}")

    df = pd.DataFrame(rows)

    print("\n" + "=" * 78)
    print(f"{'operator':<12s} {'sigma_px':>10s} {'g/d':>8s} {'l/d':>8s} {'PASS(<0.60)?':>14s}")
    print("=" * 78)
    verdict = []
    for (op, sig), sub in df.groupby(["operator", "sigma_s"], sort=False):
        s = sub.set_index("condition")
        g = s.loc["global", "mean_centre_ganglion"]
        d = s.loc["differential", "mean_centre_ganglion"]
        l = s.loc["local", "mean_centre_ganglion"]
        r_gd = g / d if d > 0 else float("nan")
        r_ld = l / d if d > 0 else float("nan")
        passed = r_gd < 0.60
        verdict.append({"operator": op, "sigma_px": sig,
                        "ratio_global_diff": r_gd, "ratio_local_diff": r_ld,
                        "pass_criterion": passed})
        print(f"{op:<12s} {sig:>10.1f} {r_gd:>8.3f} {r_ld:>8.3f} {str(passed):>14s}")

    print("\nBiological reference (Baccus 2008): ratio_global_diff = 0.45-0.52")
    print("Pre-registered gate: ratio_global_diff < 0.60")

    stamp = RetinaCore.golden_baseline().stamp()
    prov = {**stamp, "git": git_hash(REPO), "H": args.H, "W": args.W,
            "period_px": args.period_px, "step_px": args.step_px,
            "centre_r": args.centre_r, "n_frames": args.n_frames,
            "warmup": args.warmup, "seed": args.seed}
    out = REPO / "results" / "07_Neuro" / "table_e1_oms_operators.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("# " + ", ".join(f"{k}={v}" for k, v in prov.items()) + "\n")
    df.to_csv(out, mode="a", index=False)
    verdict_out = out.with_name("table_e1_oms_operator_ratios.csv")
    pd.DataFrame(verdict).to_csv(verdict_out, index=False)
    print(f"\nWrote {out}")
    print(f"Wrote {verdict_out}")


if __name__ == "__main__":
    main()
