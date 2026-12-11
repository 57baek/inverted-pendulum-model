"""Closed loop: PD balance and computed-torque tracking, hand model vs MuJoCo.

Run from anywhere:  python scripts/control_demo.py
"""
import os
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt  # type: ignore
import numpy as np  # type: ignore

from inverted_pendulum.control import circle_reference, computed_torque_controller, pd_controller
from inverted_pendulum.kinematics import start_angles_from_tilt
from inverted_pendulum.mujoco_model import MujocoPendulum
from inverted_pendulum.params import DAMPED_WITH_FRICTION as PARAMS
from inverted_pendulum.simulate import simulate

REPO = Path(__file__).resolve().parents[1]
RESULT_DIR = REPO / "results"
FIGURE_DIR = REPO / "docs" / "figures"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
N_STEPS = 3000  # 3 s at 1 ms

# ---------------------------------------------------------------------------
# STEP 1: PD balance from a 5 deg tilt
# What we have: u = -kp q - kd q_dot, kp = 9.81 N*m/rad, kd = 2.52 N*m*s/rad
# What we want: the rod back at upright, in both simulators
# Why: near upright the closed loop is I_p q_ddot + (kd + b) q_dot + (kp - U0) q = 0,
#      stable because kp > U0 = 4.905 N*m/rad.
#      w_n = sqrt((kp - U0) / I_p) = 3.836 1/s,  zeta = (kd + b) / (2 sqrt(I_p (kp - U0)))
# ---------------------------------------------------------------------------
KP, KD = 9.81, 2.52
start = start_angles_from_tilt(np.radians(5.0), np.radians(45.0))  # rad
pd = pd_controller(KP, KD)
pd_hand = simulate(start, N_STEPS, PARAMS, controller=pd)
pd_mj = MujocoPendulum(PARAMS).run(start, N_STEPS, controller=pd)

i_p, u0 = PARAMS.pivot_inertia, PARAMS.gravity_energy_scale
zeta = (KD + PARAMS.viscous_damping) / (2 * np.sqrt(i_p * (KP - u0)))
offset = PARAMS.coulomb_friction / (KP - u0)  # rad, friction can stop the rod this close to upright
print(f"PD: zeta = {zeta:.3f}, friction offset bound = {offset:.4f} rad")
print(f"PD: max |hand - MuJoCo| = {np.abs(pd_hand['angles'] - pd_mj['angles']).max():.2e} rad")
print(f"PD: final |q| (hand) = {np.abs(pd_hand['angles'][-1]).max():.4f} rad")

# ---------------------------------------------------------------------------
# STEP 2: computed-torque tracking of a small circle
# What we have: q_des(t) = A (sin w t, 1 - cos w t), A = 0.1 rad, w = pi rad/s
#               u = M v + h + g - tau_friction,  v = q_ddot_des - kd e_dot - kp e
# What we want: the rod following q_des, and the error decaying like the theory
# Why: if the model is exact, q_ddot = v, so e_ddot + kd e_dot + kp e = 0.
#      kp = 36 1/s^2, kd = 12 1/s is critically damped with rate 6 1/s
# ---------------------------------------------------------------------------
reference = circle_reference(0.1, np.pi)
ct = computed_torque_controller(reference, kp=36.0, kd=12.0, params=PARAMS)
ct_hand = simulate(np.zeros(2), N_STEPS, PARAMS, controller=ct)
ct_mj = MujocoPendulum(PARAMS).run(np.zeros(2), N_STEPS, controller=ct)
q_des = np.array([reference(t)[0] for t in ct_hand["time"]])  # rad
print(f"CT: max |hand - MuJoCo| = {np.abs(ct_hand['angles'] - ct_mj['angles']).max():.2e} rad")
print(f"CT: tracking error after 1 s = {np.abs(ct_hand['angles'] - q_des)[1000:].max():.2e} rad")

# ---------------------------------------------------------------------------
# STEP 3: figure (left: PD angles, right: computed-torque path in the (q1, q2) plane)
# ---------------------------------------------------------------------------
fig, (ax_pd, ax_ct) = plt.subplots(1, 2, figsize=(11, 4.5))
for i, label in enumerate(["q1", "q2"]):
    ax_pd.plot(pd_hand["time"], np.degrees(pd_hand["angles"][:, i]), label=f"{label} hand")
    ax_pd.plot(pd_mj["time"], np.degrees(pd_mj["angles"][:, i]), "--", label=f"{label} MuJoCo")
ax_pd.set_xlabel("time (s)")
ax_pd.set_ylabel("angle (deg)")
ax_pd.set_title(f"PD balance from 5 deg (zeta = {zeta:.2f})")
ax_pd.legend()

ax_ct.plot(np.degrees(q_des[:, 0]), np.degrees(q_des[:, 1]), "k:", label="reference")
ax_ct.plot(np.degrees(ct_hand["angles"][:, 0]), np.degrees(ct_hand["angles"][:, 1]), label="hand")
ax_ct.plot(np.degrees(ct_mj["angles"][:, 0]), np.degrees(ct_mj["angles"][:, 1]), "--", label="MuJoCo")
ax_ct.set_xlabel("q1 (deg)")
ax_ct.set_ylabel("q2 (deg)")
ax_ct.set_title("Computed-torque tracking of a circle")
ax_ct.axis("equal")
ax_ct.legend()
fig.suptitle("Damping 0.04 N*m*s/rad and Coulomb friction 0.02 N*m on both hinges")
fig.tight_layout()

fig.savefig(RESULT_DIR / f"control_demo_{TIMESTAMP}.png", dpi=150)
fig.savefig(FIGURE_DIR / "control_demo.png", dpi=150)
print("saved the figure")
plt.show()
