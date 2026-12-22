"""Side-by-side animation for the README: PI, PD and PID holding a 15 deg tilt.

Run from anywhere:  python scripts/make_animation.py
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore
from matplotlib.animation import FuncAnimation, PillowWriter  # type: ignore

from inverted_pendulum.control import PIDController, pd_controller, pi_controller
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
# STEP 1: simulate (same gains as controller_comparison.py)
# What we have: the rod upright at rest, target 15 deg on the outer hinge
# What we want: the angle at 20 frames per second
# Why: only the outer hinge moves, so a flat side view shows the whole motion
# ---------------------------------------------------------------------------
TARGET = np.radians([15.0, 0.0])  # rad
KP, KI, KD, LIMIT = 9.81, 10.0, 2.52, PARAMS.motor_torque_limit
SECONDS, FPS = 7, 20
CONTROLLERS = [("PI", pi_controller(KP, KI, TARGET, TIME_STEP, LIMIT), "#f47230"),
               ("PD", pd_controller(KP, KD, TARGET), "#257de0"),
               ("PID", PIDController(KP, KI, KD, TARGET, TIME_STEP, LIMIT), "#6a4ce2")]
every = int(1 / (FPS * TIME_STEP))
tracks = []
for _, controller, _ in CONTROLLERS:
    run = simulate(np.zeros(2), SECONDS * 1000, PARAMS, controller=controller, stop_below_horizontal=True)
    angles = run["angles"][:, 0]
    padded = np.concatenate([angles, np.full(SECONDS * 1000 - len(angles), angles[-1])])
    tracks.append(padded[::every])

# ---------------------------------------------------------------------------
# STEP 2: draw
# What we have: hinge angle q for every frame
# What we want: the rod from the pivot (0, 0) to the tip (L sin q, L cos q)
# Why: moving pictures show "falls / misses / holds" faster than a plot
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(9, 3.6))
rods, texts = [], []
for ax, (name, _, color) in zip(axes, CONTROLLERS):
    ax.plot([0, 1.1 * np.sin(TARGET[0])], [0, 1.1 * np.cos(TARGET[0])], "--", color="0.55", lw=1.5)
    ax.axhline(0, color="0.8", lw=1)
    rods.append(ax.plot([], [], color=color, lw=6, solid_capstyle="round")[0])
    ax.plot(0, 0, "o", color="0.2", ms=7)
    texts.append(ax.text(0.5, -0.02, "", transform=ax.transAxes, ha="center", va="top", color="0.2"))
    ax.set_title(name)
    ax.set_xlim(-0.35, 1.15)
    ax.set_ylim(-0.08, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
fig.suptitle("Target: 15 deg (dashed)", fontsize=11)


def draw(frame):
    for rod, text, track in zip(rods, texts, tracks):
        q = track[frame]
        rod.set_data([0, PARAMS.length * np.sin(q)], [0, PARAMS.length * np.cos(q)])
        text.set_text("fell" if q > np.pi / 2 else f"{np.degrees(q):.1f} deg")
    return rods + texts


animation = FuncAnimation(fig, draw, frames=len(tracks[0]), interval=1000 / FPS)
animation.save(RESULT_DIR / f"controllers_{TIMESTAMP}.gif", writer=PillowWriter(fps=FPS), dpi=80)
animation.save(FIGURE_DIR / "controllers.gif", writer=PillowWriter(fps=FPS), dpi=80)
print("saved the figure")
plt.show()
