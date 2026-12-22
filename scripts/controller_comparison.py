"""Hold a 15 deg tilt: P, PI, PD, PD + gravity compensation and PID.

Run from anywhere:  python scripts/controller_comparison.py
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from inverted_pendulum.control import (PIDController, gravity_compensated_pd, pd_controller,
                                       pi_controller)
from inverted_pendulum.params import DAMPED as PARAMS
from inverted_pendulum.params import TIME_STEP
from inverted_pendulum.simulate import simulate

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: the task and the gains
# What we have: the rod at rest upright, viscous damping b = 0.04 N*m*s/rad
# What we want: outer hinge at 15 deg, inner hinge at 0
# Why: a tilted target needs a constant holding torque against gravity, which
#      is exactly what separates these controllers. All share the same gains.
# ---------------------------------------------------------------------------
TARGET = np.radians([15.0, 0.0])  # rad
KP, KI, KD = 9.81, 10.0, 2.52  # N*m/rad, N*m/(rad*s), N*m*s/rad
N_STEPS = 10000  # 10 s at 1 ms
LIMIT = PARAMS.motor_torque_limit  # N*m

CONTROLLERS = [
    ("P", pd_controller(KP, 0.0, TARGET), "#f2a600"),
    ("PI", pi_controller(KP, KI, TARGET, TIME_STEP, LIMIT), "#f47230"),
    ("PD", pd_controller(KP, KD, TARGET), "#257de0"),
    ("PD + gravity", gravity_compensated_pd(KP, KD, TARGET, PARAMS), "#00b894"),
    ("PID", PIDController(KP, KI, KD, TARGET, TIME_STEP, LIMIT), "#6a4ce2"),
]

# ---------------------------------------------------------------------------
# STEP 2: simulate each controller
# What we have: the nonlinear model with the 3 N*m motor limit
# What we want: the tilt over time and where it ends
# Why: a controller can look fine on paper and still fail with a real motor limit
# ---------------------------------------------------------------------------
runs = []
print(f"{'controller':<14}{'final angle (deg)':>18}{'error (deg)':>13}")
for name, controller, color in CONTROLLERS:
    run = simulate(np.zeros(2), N_STEPS, PARAMS, controller=controller, stop_below_horizontal=True)
    runs.append((name, run, color))
    final = np.degrees(run["angles"][-1, 0])
    if run["tip_height"][-1] < 0:
        print(f"{name:<14}{'fell':>18}{'':>13}  after {run['time'][-1]:.2f} s")
    else:
        print(f"{name:<14}{final:>18.2f}{final - 15.0:>13.2f}")

# ---------------------------------------------------------------------------
# STEP 3: figure
# What we have: five tilt curves
# What we want: one plot that shows who falls, who misses and who reaches 15 deg
# Why: the differences are easiest to see on the same axes
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
ax.axhline(15.0, color="0.35", ls="--", lw=1)
ax.text(9.95, 13.2, "target 15 deg", color="0.3", fontsize=9, ha="right", va="top")
for name, run, color in runs:
    ax.plot(run["time"], np.degrees(run["angles"][:, 0]), color=color, lw=2, label=name)
ax.text(1.05, 62, "P and PI fall", color="0.2", fontsize=10)
ax.text(6.0, 30.3, "PD stops at 28.8 deg, where the motor balances gravity", color="0.2", fontsize=10, ha="center")
ax.set_xlim(0, 10)
ax.set_ylim(0, 75)
ax.set_xlabel("time (s)")
ax.set_ylabel("outer hinge angle (deg)")
ax.set_title("Holding a 15 deg tilt with the same gains")
ax.legend(frameon=False, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(RESULT_DIR / f"controller_comparison_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "controller_comparison.png", dpi=150)
print("saved the figure")
plt.show()
