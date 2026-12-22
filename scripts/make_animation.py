"""Side-by-side animation for the README: PI, PD and PID holding a 15 deg tilt.

Run from anywhere:  python scripts/make_animation.py
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore
from matplotlib.animation import FuncAnimation, PillowWriter  # type: ignore

from figstyle import EDGE_LW, FIG_WIDTH, FRAME_LW, PALETTE, REF_LW, TEXT_FS, TITLE_FS, full_frame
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
CONTROLLERS = [("PI", pi_controller(KP, KI, TARGET, TIME_STEP, LIMIT), PALETTE["soft_dark"]),
               ("PD", pd_controller(KP, KD, TARGET), PALETTE["accent"]),
               ("PID", PIDController(KP, KI, KD, TARGET, TIME_STEP, LIMIT), PALETTE["primary"])]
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
fig, axes = plt.subplots(1, 3, figsize=(FIG_WIDTH, 5.6))
rods, values = [], []
for ax, (name, _, color) in zip(axes, CONTROLLERS):
    ax.plot([0, 1.12 * np.sin(TARGET[0])], [0, 1.12 * np.cos(TARGET[0])], "--", color=PALETTE["ref"],
            lw=REF_LW, alpha=0.9, zorder=1)
    ax.plot([-0.3, 1.16], [0, 0], color=PALETTE["dark"], lw=EDGE_LW, zorder=1)
    edge = ax.plot([], [], color=PALETTE["dark"], lw=13, solid_capstyle="round", zorder=3)[0]
    fill = ax.plot([], [], color=color, lw=9.8, solid_capstyle="round", zorder=4)[0]
    rods.append((edge, fill))
    ax.plot(0, 0, "o", ms=13, mfc="white", mec=PALETTE["dark"], mew=FRAME_LW, zorder=5)
    values.append(ax.text(0.95, 0.90, "", transform=ax.transAxes, ha="right", va="center",
                          fontsize=TITLE_FS, color=color))
    ax.set_title(name, fontsize=TITLE_FS, pad=10)
    ax.set_xlim(-0.3, 1.16)
    ax.set_ylim(-0.16, 1.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    full_frame(ax)
clock = fig.text(0.015, 0.035, "", fontsize=TEXT_FS, color=PALETTE["dark"])
fig.text(0.985, 0.035, "dashed: 15 deg target", ha="right", fontsize=TEXT_FS, color=PALETTE["ref"])
fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.10, wspace=0.05)


def draw(frame):
    for (edge, fill), value, track in zip(rods, values, tracks):
        q = track[frame]
        x, y = [0, PARAMS.length * np.sin(q)], [0, PARAMS.length * np.cos(q)]
        edge.set_data(x, y)
        fill.set_data(x, y)
        value.set_text("fell" if q > np.pi / 2 else f"{np.degrees(q):.1f} deg")
    clock.set_text(f"t = {frame / FPS:.1f} s")
    return []


animation = FuncAnimation(fig, draw, frames=len(tracks[0]), interval=1000 / FPS)
animation.save(RESULT_DIR / f"controllers_{TIMESTAMP}.gif", writer=PillowWriter(fps=FPS), dpi=70)
animation.save(FIGURE_DIR / "controllers.gif", writer=PillowWriter(fps=FPS), dpi=70)
print("saved the figure")
plt.show()
