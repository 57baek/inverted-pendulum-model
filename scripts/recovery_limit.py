"""How far can the rod tip and still recover? PD vs LQR vs the motor limit.

Run from anywhere:  python scripts/recovery_limit.py   (about 20 seconds)
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from inverted_pendulum.control import pd_controller
from inverted_pendulum.lqr import lqr_controller
from inverted_pendulum.params import FRICTIONLESS as PARAMS
from inverted_pendulum.simulate import simulate

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: the limit set by the motor alone (one hinge, q2 = 0)
# What we have: I_p q_ddot = U0 sin q - u, with |u| <= u_max = 3 N*m
# What we want: the largest tilt from which ANY controller can recover
# Why: it separates "the controller is bad" from "the motor is too small"
#   Best effort is u = u_max all the way. It balances gravity at
#       q_c = arcsin(u_max / U0)
#   With constant torque, 1/2 I_p q_dot^2 + V(q) is conserved, V = U0 cos q + u_max q.
#   The last recoverable start just reaches q_c with zero speed:
#       q_dot = sqrt(2 (V(q_c) - V(q)) / I_p)
# ---------------------------------------------------------------------------
U0, I_P, U_MAX = PARAMS.gravity_energy_scale, PARAMS.pivot_inertia, PARAMS.motor_torque_limit
critical = np.arcsin(U_MAX / U0)  # rad


def potential(q):
    return U0 * np.cos(q) + U_MAX * q  # J


tilts = np.linspace(np.radians(-30.0), critical, 300)  # rad
limit_rates = np.sqrt(2.0 * (potential(critical) - potential(tilts)) / I_P)  # rad/s
print(f"motor limit at rest: {np.degrees(critical):.2f} deg")

# ---------------------------------------------------------------------------
# STEP 2: the real limit of each controller, by bisection on the simulation
# What we have: PD (hand-tuned) and LQR (optimal gains), both clipped at 3 N*m
# What we want: for each starting speed, the largest starting tilt that recovers
# Why: this uses only the simulation, so it can disagree with STEP 1
#   Bracket: q = -q_dot / Omega drifts back to upright by itself; 60 deg always falls.
# ---------------------------------------------------------------------------
DT, N_STEPS = 0.005, 1200  # s, steps (6 s)


def recovers(controller, tilt, rate):
    run = simulate([tilt, 0.0], N_STEPS, PARAMS, controller=controller, start_rates=[rate, 0.0],
                   dt=DT, stop_below_horizontal=True)
    return run["tip_height"][-1] > 0 and abs(run["angles"][-1, 0]) < np.radians(5.0)


def largest_recoverable_tilt(controller, rate):
    low, high = -rate / PARAMS.unstable_growth_rate, np.radians(60.0)
    assert recovers(controller, low, rate) and not recovers(controller, high, rate)
    for _ in range(11):  # resolution below 0.1 deg
        middle = 0.5 * (low + high)
        low, high = (middle, high) if recovers(controller, middle, rate) else (low, middle)
    return 0.5 * (low + high)


CONTROLLERS = [("PD", pd_controller(9.81, 2.52), "#257de0"),
               ("LQR", lqr_controller([0.0, 0.0], PARAMS), "#f47230")]
RATES = np.array([0.0, 0.8, 1.6, 2.4, 3.2, 4.0])  # rad/s, moving away from upright
limits = {}
for name, controller, _ in CONTROLLERS:
    limits[name] = np.array([largest_recoverable_tilt(controller, rate) for rate in RATES])
    theory = np.interp(-RATES, -limit_rates, tilts)
    gap = np.degrees(np.abs(limits[name] - theory)).max()
    print(f"{name:<4} at rest: {np.degrees(limits[name][0]):.2f} deg, "
          f"largest gap to the motor limit: {gap:.2f} deg")

# ---------------------------------------------------------------------------
# STEP 3: recovery speed from 30 deg
# What we have: both controllers recover from the same states
# What we want: what LQR does better
# Why: if the limit is the same, the difference must be in the transient
# ---------------------------------------------------------------------------
runs = []
for name, controller, color in CONTROLLERS:
    run = simulate(np.radians([30.0, 0.0]), 2500, PARAMS, controller=controller)
    outside = np.where(np.abs(run["angles"][:, 0]) > np.radians(1.0))[0]
    print(f"{name:<4} from 30 deg: within 1 deg after {run['time'][outside[-1] + 1]:.2f} s")
    runs.append((name, run, color))

# ---------------------------------------------------------------------------
# STEP 4: figure (left: recovery from 30 deg, right: the recovery limit)
# ---------------------------------------------------------------------------
fig, (ax_time, ax_limit) = plt.subplots(1, 2, figsize=(11, 4.6))
for name, run, color in runs:
    ax_time.plot(run["time"], np.degrees(run["angles"][:, 0]), color=color, lw=2, label=name)
ax_time.set_xlabel("time (s)")
ax_time.set_ylabel("tilt (deg)")
ax_time.set_title("From 30 deg at rest: LQR is faster")

ax_limit.fill_betweenx(limit_rates, -30.0, np.degrees(tilts), color="0.93")
ax_limit.plot(np.degrees(tilts), limit_rates, color="0.25", lw=2, label="motor limit (theory)")
for (name, _, color), marker, size in zip(CONTROLLERS, ["o", "x"], [10, 7]):
    ax_limit.plot(np.degrees(limits[name]), RATES, marker, ms=size, mfc="none", mew=2, color=color,
                  label=f"{name} (simulation)")
ax_limit.text(-27, 0.5, "recovers", color="0.2")
ax_limit.text(27, 3.0, "falls", color="0.2")
ax_limit.set_xlim(-30, 45)
ax_limit.set_ylim(-0.12, 4.4)
ax_limit.set_xlabel("starting tilt (deg)")
ax_limit.set_ylabel("starting speed (rad/s)")
ax_limit.set_title("The motor sets the limit, not the controller")
for ax in (ax_time, ax_limit):
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
fig.tight_layout()

fig.savefig(RESULT_DIR / f"recovery_limit_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "recovery_limit.png", dpi=150)
print("saved the figure")
plt.show()
