"""MuJoCo reference model: the independent check for the hand model.

Nothing in the hand model uses MuJoCo. This file only builds the same physical
system in MuJoCo and runs it with the same log convention as simulate.py.

Two hinges on one body: MuJoCo applies jx (about x) first, then jy (about the
rotated y axis), which is the same R = R_x(q1) R_y(q2) as kinematics.py.
"""
from typing import Optional

import mujoco  # type: ignore
import numpy as np  # type: ignore

from .control import Controller
from .params import TIME_STEP, PendulumParams


def build_xml(params: PendulumParams, dt: float = TIME_STEP) -> str:
    """MJCF for the rod. Inertia given explicitly about the center of mass (kg*m^2)."""
    i_c, i_zz, limit = params.center_inertia, params.axial_inertia, params.motor_torque_limit
    return f"""
            <mujoco>
            <compiler angle="radian"/>
            <option gravity="0 0 -{params.gravity}" timestep="{dt}" integrator="RK4">
                <flag energy="enable"/>
            </option>
            <worldbody>
                <body name="rod">
                <inertial pos="0 0 {params.length / 2}" mass="{params.mass}" diaginertia="{i_c} {i_c} {i_zz}"/>
                <joint name="jx" type="hinge" axis="1 0 0" damping="{params.viscous_damping}" frictionloss="{params.coulomb_friction}"/>
                <joint name="jy" type="hinge" axis="0 1 0" damping="{params.viscous_damping}" frictionloss="{params.coulomb_friction}"/>
                <geom type="capsule" fromto="0 0 0 0 0 {params.length}" size="{params.radius}" contype="0" conaffinity="0"/>
                <site name="tip" pos="0 0 {params.length}" size="0.03"/>
                </body>
            </worldbody>
            <actuator>
                <motor joint="jx" gear="{params.motor_gear}" ctrllimited="true" ctrlrange="-{limit} {limit}"/>
                <motor joint="jy" gear="{params.motor_gear}" ctrllimited="true" ctrlrange="-{limit} {limit}"/>
            </actuator>
            </mujoco>
            """


class MujocoPendulum:
    """MuJoCo model of the same rod, with run() matching simulate()."""

    def __init__(self, params: PendulumParams, dt: float = TIME_STEP):
        self.params, self.dt = params, dt
        self.model = mujoco.MjModel.from_xml_string(build_xml(params, dt))
        self.data = mujoco.MjData(self.model)
        self.tip_id = self.model.site("tip").id

    def run(self, start_angles: np.ndarray, n_steps: int, controller: Optional[Controller] = None,
            start_rates: Optional[np.ndarray] = None, stop_below_horizontal: bool = False) -> dict:
        """Same keys and row convention as simulate(): row k is the state at t = (k + 1) dt."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[:] = start_angles
        d.qvel[:] = 0.0 if start_rates is None else start_rates
        mujoco.mj_forward(m, d)

        if hasattr(controller, "reset"):
            controller.reset()  # stateful controllers (PID) start every run from zero

        logs = {"time": [], "angles": [], "rates": [], "energy": [], "tip_height": [], "command": []}
        for k in range(n_steps):
            if controller is not None:
                d.ctrl[:] = controller(d.qpos.copy(), d.qvel.copy(), k * self.dt)
            logs["command"].append(d.ctrl.copy())
            mujoco.mj_step(m, d)
            logs["time"].append((k + 1) * self.dt)
            logs["angles"].append(d.qpos.copy())
            logs["rates"].append(d.qvel.copy())
            logs["energy"].append(d.energy[0] + d.energy[1])
            logs["tip_height"].append(d.site_xpos[self.tip_id][2])
            if stop_below_horizontal and logs["tip_height"][-1] < 0:
                break
        return {key: np.array(value) for key, value in logs.items()}

    def mass_matrix_and_bias(self, angles: np.ndarray, rates: np.ndarray):
        """MuJoCo's M(q) (kg*m^2) and qfrc_bias = h + g (N*m) at a given state."""
        m, d = self.model, self.data
        d.qpos[:], d.qvel[:] = angles, rates
        mujoco.mj_forward(m, d)
        # Build M column by column: M e_j is column j. mj_mulM has the same
        # signature across MuJoCo versions (mj_fullM does not).
        mass = np.zeros((m.nv, m.nv))
        for j in range(m.nv):
            column = np.zeros(m.nv)
            mujoco.mj_mulM(m, d, column, np.eye(m.nv)[j])
            mass[:, j] = column
        return mass, d.qfrc_bias.copy()
