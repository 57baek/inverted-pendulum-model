"""Free fall: hand model (RK4) vs MuJoCo for three physics stages.

Stage A: frictionless            tolerance 1e-6 rad
Stage B: viscous damping         tolerance 1e-6 rad
Stage C: damping + Coulomb       tolerance 1e-3 rad (different friction models)

Run from anywhere:  python scripts/free_fall_vs_mujoco.py
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from figstyle import FIG_WIDTH, PALETTE, REF_LW, SERIES_LW, TEXT_FS, framed_legend, style_axes
from inverted_pendulum.kinematics import start_angles_from_tilt, tilt_angle
from inverted_pendulum.mujoco_model import MujocoPendulum
from inverted_pendulum.params import DAMPED, DAMPED_WITH_FRICTION, FRICTIONLESS
from inverted_pendulum.simulate import simulate

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: start state
# What we have: tilt 5 deg toward the 45 deg direction (between +x and +y), at rest
# What we want: the hinge angles (q1, q2) for that tilt
# Why: both simulators must start from exactly the same state
#   q2 = arcsin(sin t cos d),  q1 = arcsin(-sin t sin d / cos q2)
# ---------------------------------------------------------------------------
START = start_angles_from_tilt(np.radians(5.0), np.radians(45.0))  # rad
N_STEPS = 3000  # steps of 1 ms, the run stops once the tip passes horizontal

STAGES = [
    ("A: frictionless", FRICTIONLESS, 1e-6),
    ("B: viscous damping", DAMPED, 1e-6),
    ("C: damping + Coulomb", DAMPED_WITH_FRICTION, 1e-3),
]

# ---------------------------------------------------------------------------
# STEP 2: run both simulators for each stage
# What we have: hand model M(q) q_ddot + h + g = tau, integrated with RK4 at 1 ms
# What we want: angle logs from the hand model and from MuJoCo, row k at t = (k+1) dt
# Why: MuJoCo is an independent physics engine; matching it checks both the
#      derivation and the code
# ---------------------------------------------------------------------------
results = []
for name, params, tol in STAGES:
    hand = simulate(START, N_STEPS, params, stop_below_horizontal=True)
    mj = MujocoPendulum(params).run(START, N_STEPS, stop_below_horizontal=True)
    error = np.abs(hand["angles"] - mj["angles"])  # rad
    results.append((name, hand, mj, error, tol))

# ---------------------------------------------------------------------------
# STEP 3: error table
# What we have: per-row angle errors e_k = |q_hand - q_MuJoCo|
# What we want: max error vs the tolerance fixed in advance
# Why: a pass/fail rule decided before looking keeps the check honest
# ---------------------------------------------------------------------------
print(f"{'stage':<24}{'max error (rad)':>18}{'tolerance (rad)':>18}  result")
for name, _, _, error, tol in results:
    print(f"{name:<24}{error.max():>18.2e}{tol:>18.0e}  {'PASS' if error.max() <= tol else 'FAIL'}")

# ---------------------------------------------------------------------------
# STEP 4: figure
# What we have: tilt from both simulators and the angle error for each stage
# What we want: top, the two simulators on top of each other; bottom, the error
# Why: the curves overlap, so the error needs its own log-scale panel
# ---------------------------------------------------------------------------
COLORS = [PALETTE["primary"], PALETTE["accent"], PALETTE["secondary"]]
FLOOR = 1e-17  # rad, so exact zeros can be drawn on a log axis
fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(FIG_WIDTH, 11), sharex=True)
for (name, hand, mj, error, tol), color in zip(results, COLORS):
    ax_top.plot(hand["time"], np.degrees(tilt_angle(hand["angles"])), color=color, lw=SERIES_LW, label=name)
    ax_top.plot(mj["time"][::60], np.degrees(tilt_angle(mj["angles"][::60])), "o", ms=9, mfc="white",
                mec=color, mew=2.0)
    ax_bottom.semilogy(hand["time"], np.maximum(error.max(axis=1), FLOOR), color=color, lw=SERIES_LW)
ax_top.plot([], [], "o", ms=9, mfc="white", mec=PALETTE["dark"], mew=2.0, label="MuJoCo")
for tol, height, text in [(1e-3, 3e-3, "tolerance for C"), (1e-6, 5e-8, "tolerance for A and B")]:
    ax_bottom.axhline(tol, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9, zorder=1)
    ax_bottom.text(0.985, height, text, color=PALETTE["ref"], fontsize=TEXT_FS, ha="right")
ax_bottom.set_xlim(-0.01, 1.0)
ax_bottom.set_ylim(FLOOR / 2, 1e-1)
style_axes(ax_top, "Free fall from 5 deg: hand model (lines) vs MuJoCo (circles)", ylabel="Tilt from upright (deg)")
style_axes(ax_bottom, "Difference between the two", "Time (s)", "Largest angle error (rad)")
framed_legend(ax_top, loc="upper left")
fig.tight_layout()

fig.savefig(RESULT_DIR / f"free_fall_vs_mujoco_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "free_fall_vs_mujoco.png", dpi=150)
print("saved the figure")
plt.show()
