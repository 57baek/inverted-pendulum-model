"""Hand simulator: RK4 on the hand-derived equations of motion.

Log convention (same as the MuJoCo runner, so rows line up one to one):
  - the controller is called at the START of each step with the current state
  - the state is logged AFTER the step, so row k is the state at t = (k + 1) dt
"""
from typing import Optional

import numpy as np  # type: ignore

from .control import Controller
from .dynamics import state_derivative, total_energy
from .integrators import rk4_step
from .kinematics import tip_position
from .params import TIME_STEP, PendulumParams


def simulate(start_angles: np.ndarray, n_steps: int, params: PendulumParams,
             controller: Optional[Controller] = None, start_rates: Optional[np.ndarray] = None,
             dt: float = TIME_STEP, stop_below_horizontal: bool = False) -> dict:
    """Run the hand model and return logs as arrays.

    keys: time (s), angles (rad), rates (rad/s), energy (J), tip_height (m), command (N*m)
    """
    rates0 = np.zeros(2) if start_rates is None else np.asarray(start_rates, dtype=float)
    state = np.concatenate([np.asarray(start_angles, dtype=float), rates0])

    if hasattr(controller, "reset"):
        controller.reset()  # stateful controllers (PID) start every run from zero

    logs = {"time": [], "angles": [], "rates": [], "energy": [], "tip_height": [], "command": []}
    for k in range(n_steps):
        time = k * dt
        command = np.zeros(2) if controller is None else controller(state[:2], state[2:], time)
        state = rk4_step(lambda y: state_derivative(y, command, params), state, dt)

        logs["time"].append((k + 1) * dt)
        logs["angles"].append(state[:2].copy())
        logs["rates"].append(state[2:].copy())
        logs["energy"].append(total_energy(state, params))
        logs["tip_height"].append(tip_position(state[:2], params)[2])
        logs["command"].append(np.asarray(command, dtype=float).copy())
        if stop_below_horizontal and logs["tip_height"][-1] < 0:
            break
    return {key: np.array(value) for key, value in logs.items()}
