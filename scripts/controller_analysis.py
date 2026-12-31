"""P, PI, PD, PD + gravity, PID, LQR and MPC on the same tasks, with the same motor.

Run from anywhere:  python scripts/controller_analysis.py   (about 2 minutes)
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from figstyle import (EDGE_LW, FIG_WIDTH, PALETTE, REF_LW, SERIES_LW, TEXT_FS, framed_legend,
                      style_axes)
from inverted_pendulum.control import (PIDController, gravity_compensated_pd, pd_controller,
                                       pi_controller)
from inverted_pendulum.lqr import bryson_weights, lqr_controller
from inverted_pendulum.mpc import MPCController
from inverted_pendulum.params import DAMPED as ROD
from inverted_pendulum.params import TIME_STEP, PendulumParams
from inverted_pendulum.simulate import simulate

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: the controllers
# What we have: one rod model and the 3 N*m motor limit
# What we want: every controller aimed at the same target
# Why: P to PID share one set of gains, LQR and MPC share one model and one cost,
#      so each difference comes from one added idea
# ---------------------------------------------------------------------------
KP, KI, KD = 9.81, 10.0, 2.52  # N*m/rad, N*m/(rad*s), N*m*s/rad
LIMIT = ROD.motor_torque_limit  # N*m
CONTROLLERS = {
    "P": (lambda q: pd_controller(KP, 0.0, q), PALETTE["soft"]),
    "PI": (lambda q: pi_controller(KP, KI, q, TIME_STEP, LIMIT), PALETTE["soft_dark"]),
    "PD": (lambda q: pd_controller(KP, KD, q), PALETTE["accent"]),
    "PD + gravity": (lambda q: gravity_compensated_pd(KP, KD, q, ROD), PALETTE["secondary"]),
    "PID": (lambda q: PIDController(KP, KI, KD, q, TIME_STEP, LIMIT), PALETTE["primary"]),
    "PID + gravity": (lambda q: PIDController(KP, KI, KD, q, TIME_STEP, LIMIT, feedforward=ROD), "#8fb3e6"),
    "LQR": (lambda q: lqr_controller(q, ROD), PALETTE["tertiary"]),
    "MPC": (lambda q: MPCController(q, ROD), PALETTE["dark"]),
}


def move_to(make_controller, degrees, seconds=10.0, rod=ROD):
    """Start upright at rest and move the outer hinge to `degrees`."""
    controller = make_controller(np.radians([degrees, 0.0]))
    return simulate(np.zeros(2), int(seconds / TIME_STEP), rod, controller=controller,
                    stop_below_horizontal=True)


def fell(run):
    return run["tip_height"][-1] < 0


def settling_time(run, target=15.0):
    """Time (s) after which the angle stays within 0.5 deg of the target, or None."""
    outside = np.where(np.abs(np.degrees(run["angles"][:, 0]) - target) > 0.5)[0][-1]
    return run["time"][outside + 1] if outside + 1 < len(run["time"]) else None


def steepest_target(make_controller):
    """Largest whole-degree target (deg) that does not end in a fall."""
    low, high = 0, 38  # deg: 0 always works, 38 is beyond the motor
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if fell(move_to(make_controller, middle)) else (middle, high)
    return low


# ---------------------------------------------------------------------------
# STEP 2: hold 15 deg, with the right model and with a rod 10% heavier than the model
# What we have: all eight controllers
# What we want: final error, overshoot and settling time (to within 0.5 deg)
# Why: the heavier rod shows who depends on the model being right
# ---------------------------------------------------------------------------
heavy = PendulumParams(mass=1.1, viscous_damping=ROD.viscous_damping)
print(f"{'hold 15 deg':<14}{'error (deg)':>12}{'overshoot (deg)':>17}{'settled (s)':>13}{'error, +10% mass':>18}")
for name, (make, _) in CONTROLLERS.items():
    run, heavy_run = move_to(make, 15.0), move_to(make, 15.0, rod=heavy)
    heavy_error = np.degrees(heavy_run["angles"][-1, 0]) - 15.0  # deg
    heavy_text = "falls" if fell(heavy_run) else f"{heavy_error:.2f}"
    if fell(run):
        print(f"{name:<14}{'falls':>12}{'':>17}{'':>13}{heavy_text:>18}")
        continue
    angle = np.degrees(run["angles"][:, 0])
    settled = f"{settling_time(run):.2f}" if settling_time(run) else "never"
    overshoot = max(angle.max() - 15.0, 0.0)  # deg
    print(f"{name:<14}{angle[-1] - 15.0:>12.2f}{overshoot:>17.1f}{settled:>13}{heavy_text:>18}")

# the integral must end at (missing holding torque) / ki, and that fixes the net overshoot area
for name, missing in [("PID", ROD.gravity_energy_scale * np.sin(np.radians(15.0))), ("PID + gravity", 0.0)]:
    area = np.sum(np.degrees(move_to(CONTROLLERS[name][0], 15.0, seconds=20.0)["angles"][:, 0]) - 15.0) * TIME_STEP
    print(f"net overshoot area, {name}: predicted {np.degrees(missing / KI):.2f}, simulated {area:.2f} deg*s")

# ---------------------------------------------------------------------------
# STEP 3: the steepest target each controller can move to
# What we have: a motor that can hold up to arcsin(3 / U0) = 37.7 deg
# What we want: the largest whole-degree target that does not end in a fall
# Why: near the limit, gravity uses up most of the torque and little is left for braking
# ---------------------------------------------------------------------------
physical_limit = np.degrees(np.arcsin(LIMIT / ROD.gravity_energy_scale))
steepest = {name: steepest_target(make) for name, (make, _) in CONTROLLERS.items()}
print(f"steepest target (deg), motor limit {physical_limit:.1f}: {steepest}")

# ---------------------------------------------------------------------------
# STEP 4: is LQR just tuned badly?
# What we have: LQR and MPC with the same cost, for three tunings
# What we want: speed (settling at 15 deg) and steepest target for each
# Why: a slower LQR might also reach steep targets, and a fair comparison has to check
#   angle_scale is the acceptable angle error in Bryson's rule: smaller means more aggressive
# ---------------------------------------------------------------------------
print(f"{'tuning':<24}{'LQR settles (s)':>16}{'steepest':>10}{'MPC settles (s)':>17}{'steepest':>10}")
for label, angle_scale in [("fast (0.03 rad)", 0.03), ("default (0.1 rad)", 0.1), ("slow (0.3 rad)", 0.3)]:
    weights = bryson_weights(angle_scale, 0.5, LIMIT)
    row = f"{label:<24}"
    for controller, width in [(lqr_controller, 16), (MPCController, 17)]:
        def make(target, controller=controller):
            return controller(target, ROD, q=weights[0], r=weights[1])
        row += f"{settling_time(move_to(make, 15.0)):>{width}.2f}{steepest_target(make):>10}"
    print(row)

# ---------------------------------------------------------------------------
# STEP 5: figure
# What we have: a 35 deg move with LQR and MPC, and the steepest target of all eight
# What we want: left, the moment where LQR and MPC separate; right, the ranking
# Why: LQR and MPC have the same model and cost, so the gap is the value of knowing the limit
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(FIG_WIDTH, 8.6))
grid = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1.25, 1])
ax_angle, ax_torque = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0])
ax_bars = fig.add_subplot(grid[:, 1])
for name in ("LQR", "MPC"):
    make, color = CONTROLLERS[name]
    run = move_to(make, 35.0, seconds=2.0)
    ax_angle.plot(run["time"], np.degrees(run["angles"][:, 0]), color=color, lw=SERIES_LW, label=name)
    ax_torque.plot(run["time"], np.clip(run["command"][:, 0], -LIMIT, LIMIT), color=color, lw=SERIES_LW)
ax_angle.axhline(35.0, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9, zorder=1)
ax_angle.text(0.04, 37.5, "target 35 deg", color=PALETTE["ref"], fontsize=TEXT_FS)
for sign in (-1, 1):
    ax_torque.axhline(sign * LIMIT, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9, zorder=1)
ax_torque.text(1.96, 3.3, "motor limit", color=PALETTE["ref"], fontsize=TEXT_FS, ha="right")
ax_angle.set_xlim(0, 2)
ax_angle.set_ylim(0, 70)
ax_torque.set_xlim(0, 2)
ax_torque.set_ylim(-4.2, 5.0)
for ax in (ax_angle, ax_torque):
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
style_axes(ax_angle, "Same tuning: LQR falls, MPC does not", ylabel="Angle (deg)")
style_axes(ax_torque, "", "Time (s)", "Torque (N m)")
framed_legend(ax_angle, loc="upper left")

names = list(CONTROLLERS)[::-1]
ax_bars.barh(names, [steepest[n] for n in names], color=[CONTROLLERS[n][1] for n in names], height=0.62,
             edgecolor=PALETTE["dark"], linewidth=EDGE_LW, zorder=3)
for i, name in enumerate(names):
    ax_bars.text(steepest[name] + 0.8, i, f"{steepest[name]}" if steepest[name] else "falls", va="center",
                 fontsize=TEXT_FS, color=PALETTE["dark"],
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
ax_bars.axvline(physical_limit, color=PALETTE["ref"], ls="--", lw=REF_LW, alpha=0.9, zorder=2)
ax_bars.text(physical_limit - 0.6, len(names) - 0.38, "motor limit 37.7", color=PALETTE["ref"], fontsize=TEXT_FS,
             ha="right")
ax_bars.set_yticks(range(len(names)), [n.replace(" + ", " +\n") for n in names])
ax_bars.set_xlim(0, 45)
ax_bars.set_ylim(-0.6, len(names) + 0.1)
style_axes(ax_bars, "Steepest target without a fall", "Target (deg)")
fig.tight_layout()

fig.savefig(RESULT_DIR / f"controller_analysis_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "controller_analysis.png", dpi=150)
print("saved the figure")
plt.show()
