"""Controllers. Each returns a motor command (N*m) for both hinges.

A controller is any function  command = controller(angles, rates, time).
It is called once at the start of every step and the command is held over the step.
"""
from typing import Callable

import numpy as np  # type: ignore

from .dynamics import friction_torque, gravity_torque, mass_matrix, velocity_bias_torque
from .params import PendulumParams

Controller = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def constant_command(command: np.ndarray) -> Controller:
    """Open loop: the same command every step (N*m)."""
    command = np.asarray(command, dtype=float)
    return lambda angles, rates, time: command


def hold_command(hold_angles: np.ndarray, params: PendulumParams) -> Controller:
    """Open loop gravity cancellation: u = g(q0) keeps the rod still at q0 (if at rest).
    The equilibrium is unstable: any error grows like exp(3.8 t)."""
    return constant_command(gravity_torque(np.asarray(hold_angles), params))


def pd_controller(kp: float, kd: float) -> Controller:
    """PD balance about upright: u = -kp q - kd q_dot.

    kp in N*m/rad, kd in N*m*s/rad. Near upright the closed loop is
        I_p q_ddot + (kd + b) q_dot + (kp - U0) q = 0,
    stable when kp > U0 = m g L / 2.
    """
    return lambda angles, rates, time: -kp * angles - kd * rates


def circle_reference(amplitude: float, frequency: float):
    """Reference that starts at upright and traces a small circle.

    q_des(t) = A (sin w t, 1 - cos w t)     (rad)
    returns (q_des, q_dot_des, q_ddot_des) in rad, rad/s, rad/s^2
    """
    def reference(time: float):
        s, c = np.sin(frequency * time), np.cos(frequency * time)
        q = amplitude * np.array([s, 1.0 - c])
        q_dot = amplitude * frequency * np.array([c, s])
        q_ddot = amplitude * frequency**2 * np.array([-s, c])
        return q, q_dot, q_ddot
    return reference


def computed_torque_controller(reference, kp: float, kd: float, params: PendulumParams) -> Controller:
    """Computed torque (feedback linearization).

    v = q_ddot_des - kd e_dot - kp e,        e = q - q_des
    u = M(q) v + h(q, q_dot) + g(q) - tau_friction(q_dot)

    With an exact model and no saturation, the plant becomes q_ddot = v, so the
    error obeys e_ddot + kd e_dot + kp e = 0. kp in 1/s^2, kd in 1/s.
    """
    def controller(angles, rates, time):
        q_des, q_dot_des, q_ddot_des = reference(time)
        error, error_rate = angles - q_des, rates - q_dot_des
        v = q_ddot_des - kd * error_rate - kp * error
        return (mass_matrix(angles, params) @ v
                + velocity_bias_torque(angles, rates, params)
                + gravity_torque(angles, params)
                - friction_torque(rates, params))
    return controller
