"""3D animation for the top of the README: the rod without and with a controller.

Run from anywhere:  python scripts/make_3d_animation.py
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore
from matplotlib.animation import FuncAnimation, PillowWriter  # type: ignore

from figstyle import EDGE_LW, FIG_WIDTH, FRAME_LW, PALETTE, TEXT_FS, TITLE_FS, full_frame
from inverted_pendulum.kinematics import start_angles_from_tilt, tilt_angle, tip_position
from inverted_pendulum.lqr import lqr_controller
from inverted_pendulum.params import FRICTIONLESS, TIME_STEP
from inverted_pendulum.params import DAMPED as PARAMS
from inverted_pendulum.simulate import simulate

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# ---------------------------------------------------------------------------
# STEP 1: simulate the same three starts with and without control
# What we have: the hand model, started at rest with a 37 deg tilt in three directions
# What we want: hinge angles without a controller and with one (LQR, 3 N*m motor limit)
# Why: three directions show that the rod really can fall any way, and 37 deg is just inside
#      the 37.7 deg limit of the 3 N*m motors (see recovery_limit.py)
#   lean direction d is measured from +x toward +y, see kinematics.start_angles_from_tilt
# ---------------------------------------------------------------------------
TILT = np.radians(37.0)  # rad
DIRECTIONS = np.radians([-15.0, 95.0, 215.0])  # rad
SECONDS, FPS, SLOW = 1.7, 20, 2  # s simulated per start, frames/s, slow-motion factor
HOLD, END_HOLD = 7, 20  # still frames before each release and at the end
N_STEPS = int(SECONDS / TIME_STEP)
every = int(1 / (FPS * SLOW * TIME_STEP))  # simulation steps per frame


def sampled_run(start, controller):
    run = simulate(start, N_STEPS, PARAMS, controller=controller, stop_below_horizontal=True)
    angles = np.vstack([start, run["angles"]])
    angles = np.vstack([angles, np.repeat(angles[-1:], N_STEPS + 1 - len(angles), axis=0)])
    return angles[::every]


starts = [start_angles_from_tilt(TILT, direction) for direction in DIRECTIONS]
PANELS = [("No controller", None, PALETTE["soft_dark"]),
          ("With controller", lqr_controller([0.0, 0.0], FRICTIONLESS), PALETTE["secondary"])]
tracks = [[sampled_run(start, controller) for start in starts] for _, controller, _ in PANELS]
frames_per_start = HOLD + len(tracks[0][0])

# ---------------------------------------------------------------------------
# STEP 2: the scene
# What we have: angles (q1, q2) for every frame
# What we want: base plate, outer hinge, tilting ring with the inner axle, rod, shadow, tip path
# Why: the ring turns with q1 only and the rod with both, so the two hinges are visible
#   ring point:  R_x(q1) (rho cos a, rho sin a, 0)
#   rod tip:     L u(q), from kinematics.tip_position
# ---------------------------------------------------------------------------
FLOOR, RING = -0.24, 0.20  # m, plate height and ring radius (drawing only)
circle = np.linspace(0.0, 2.0 * np.pi, 80)

fig = plt.figure(figsize=(FIG_WIDTH, 6.9))
scenes = []
for i, (name, _, color) in enumerate(PANELS):
    left = 0.012 + i * 0.4935
    frame = fig.add_axes([left, 0.085, 0.4825, 0.825])
    frame.set_xticks([])
    frame.set_yticks([])
    frame.set_title(name, fontsize=TITLE_FS, pad=10)
    full_frame(frame)
    ax = fig.add_axes([left - 0.036, 0.03, 0.5545, 0.937], projection="3d", computed_zorder=False)
    ax.patch.set_alpha(0.0)
    ax.set_axis_off()
    ax.view_init(elev=24, azim=-62)
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.8, 0.8)
    ax.set_zlim(FLOOR, 1.0)
    ax.set_box_aspect((1.6, 1.6, 1.0 - FLOOR), zoom=1.16)

    for radius, face in [(0.85, "#efefef"), (0.45, "#e4e4e4")]:
        x, y = radius * np.cos(circle), radius * np.sin(circle)
        ax.plot_trisurf(np.append(x, 0), np.append(y, 0), np.full(81, FLOOR), color=face, lw=0,
                        antialiased=False, shade=False, zorder=0)
        ax.plot(x, y, FLOOR, color=PALETTE["soft"], lw=EDGE_LW, zorder=1)
    for side in (-1, 1):  # posts and motors of the outer hinge, fixed along x
        ax.plot([side * 0.32] * 2, [0, 0], [FLOOR, 0], color=PALETTE["dark"], lw=4, zorder=3)
        ax.plot([side * RING, side * 0.32], [0, 0], [0, 0], color=PALETTE["dark"], lw=4, zorder=3)
        ax.plot([side * 0.32], [0], [0], "s", ms=11, mfc="white", mec=PALETTE["dark"], mew=FRAME_LW, zorder=4)
    scenes.append({
        "shadow": ax.plot([], [], [], color=PALETTE["soft"], lw=8, solid_capstyle="round", zorder=2)[0],
        "ring": ax.plot([], [], [], color=PALETTE["dark"], lw=4, zorder=4)[0],
        "inner": ax.plot([], [], [], "o-", lw=4, color=PALETTE["dark"], ms=9, mfc="white",
                         mec=PALETTE["dark"], mew=FRAME_LW, zorder=5)[0],  # axle the rod turns on
        "paths": [ax.plot([], [], [], color=PALETTE["ref"], lw=2.6, zorder=5)[0] for _ in starts],
        "edge": ax.plot([], [], [], color=PALETTE["dark"], lw=13, solid_capstyle="round", zorder=6)[0],
        "fill": ax.plot([], [], [], color=color, lw=9.8, solid_capstyle="round", zorder=7)[0],
        "value": frame.text(0.965, 0.93, "", transform=frame.transAxes, ha="right", va="center",
                            fontsize=TITLE_FS, color=color),
    })
clock = fig.text(0.012, 0.028, "", fontsize=TEXT_FS, color=PALETTE["dark"])
fig.text(0.988, 0.028, "red: path of the tip", ha="right", fontsize=TEXT_FS, color=PALETTE["ref"])

# ---------------------------------------------------------------------------
# STEP 3: animate
# What we have: the scene and three starts in a row
# What we want: tip paths that stay on screen after each start
# Why: at the end, the left panel shows three falls in three directions
# ---------------------------------------------------------------------------


def draw(frame_index):
    start_index, k = divmod(min(frame_index, frames_per_start * len(starts) - 1), frames_per_start)
    k = max(0, k - HOLD)
    for scene, runs in zip(scenes, tracks):
        q = runs[start_index][k]
        tip = tip_position(q, PARAMS)
        for part in ("edge", "fill"):
            scene[part].set_data_3d([0, tip[0]], [0, tip[1]], [0, tip[2]])
        scene["shadow"].set_data_3d([0, tip[0]], [0, tip[1]], [FLOOR, FLOOR])
        x, y = RING * np.cos(circle), RING * np.sin(circle)
        scene["ring"].set_data_3d(x, y * np.cos(q[0]), y * np.sin(q[0]))
        ends = np.array([-RING, RING])
        scene["inner"].set_data_3d([0, 0], ends * np.cos(q[0]), ends * np.sin(q[0]))
        for j, path in enumerate(scene["paths"]):
            if j > start_index:
                path.set_data_3d([], [], [])
                continue
            last = k if j == start_index else len(runs[j]) - 1
            path.set_data_3d(*np.array([tip_position(a, PARAMS) for a in runs[j][: last + 1]]).T)
        tilt = np.degrees(tilt_angle(q))
        scene["value"].set_text("fell" if tilt >= 90 else f"{tilt:.0f} deg")
    clock.set_text(f"start {start_index + 1} of {len(starts)}   t = {k * every * TIME_STEP:.2f} s   (half speed)")
    return []


if __name__ == "__main__":
    for (name, _, _), runs in zip(PANELS, tracks):
        final = ", ".join(f"{np.degrees(tilt_angle(run[-1])):.1f}" for run in runs)
        print(f"{name:<16} final tilt (deg): {final}")
    animation = FuncAnimation(fig, draw, frames=frames_per_start * len(starts) + END_HOLD,
                              interval=1000 / FPS)
    animation.save(RESULT_DIR / f"gimbal_3d_{TIMESTAMP}.gif", writer=PillowWriter(fps=FPS), dpi=70)
    animation.save(FIGURE_DIR / "gimbal_3d.gif", writer=PillowWriter(fps=FPS), dpi=70)
    print("saved the figure")
    plt.show()
