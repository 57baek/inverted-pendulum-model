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
COLORS = ["#257de0", "#f47230", "#00b894"]
FLOOR = 1e-17  # rad, so exact zeros can be drawn on a log axis
fig, (ax_top, ax_bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
for (name, hand, mj, error, tol), color in zip(results, COLORS):
    ax_top.plot(hand["time"], np.degrees(tilt_angle(hand["angles"])), color=color, lw=2, label=name)
    ax_top.plot(mj["time"][::60], np.degrees(tilt_angle(mj["angles"][::60])), "o", ms=5, mfc="none", color=color)
    ax_bottom.semilogy(hand["time"], np.maximum(error.max(axis=1), FLOOR), color=color, lw=1.5, label=name)
ax_top.plot([], [], "o", ms=5, mfc="none", color="0.3", label="MuJoCo (circles)")
ax_bottom.axhline(1e-3, color="0.45", ls="--", lw=1)
ax_bottom.text(0.78, 1.6e-3, "tolerance for C", color="0.3", fontsize=9)
ax_bottom.axhline(1e-6, color="0.45", ls="--", lw=1)
ax_bottom.text(0.78, 1.2e-7, "tolerance for A and B", color="0.3", fontsize=9)
ax_top.set_ylabel("tilt from upright (deg)")
ax_top.set_title("Free fall from 5 deg: hand model (lines) and MuJoCo (circles)")
ax_top.legend(fontsize=9, frameon=False)
ax_bottom.set_xlabel("time (s)")
ax_bottom.set_ylabel("largest angle error (rad)")
ax_bottom.set_ylim(FLOOR / 2, 1e-1)
for ax in (ax_top, ax_bottom):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(RESULT_DIR / f"free_fall_vs_mujoco_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "free_fall_vs_mujoco.png", dpi=150)
print("saved the figure")
plt.show()
