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


def pd_controller(kp: float, kd: float, target=(0.0, 0.0)) -> Controller:
    """PD about a target pose: u = -kp (q - q_target) - kd q_dot.

    kp in N*m/rad, kd in N*m*s/rad, target in rad (default: upright).
    Near upright the closed loop is
        I_p q_ddot + (kd + b) q_dot + (kp - U0) q = 0,
    stable when kp > U0 = m g L / 2.
    At a tilted target there is no term that supplies the holding torque, so the
    rod settles where kp (q - q_target) balances gravity: a steady-state error.
    """
    target = np.asarray(target, dtype=float)
    return lambda angles, rates, time: -kp * (angles - target) - kd * rates


def gravity_compensated_pd(kp: float, kd: float, target, model: PendulumParams) -> Controller:
    """PD plus gravity compensation: u = g_model(q) - kp (q - q_target) - kd q_dot.

    The model term g(q) supplies the torque that holds the rod against gravity,
    using the MEASURED angles. With an exact model, gravity cancels and the closed
    loop is M q_ddot = -kp e - kd q_dot: the rod settles exactly at the target.
    `model` may differ from the true plant (for example a 10% mass error); then
    a small steady-state error remains, about (model error in U0) sin(tilt) / kp.
    """
    target = np.asarray(target, dtype=float)

    def controller(angles, rates, time):
        return gravity_torque(angles, model) - kp * (angles - target) - kd * rates
    return controller


class PIDController:
    """PID about a target pose, with optional gravity feedforward and anti-windup.

    u = u_ff(q) - kp e - ki z - kd q_dot,     e = q - q_target,   z = integral of e dt

    - At equilibrium z_dot = e = 0, so the rod settles EXACTLY at the target, and
      ki z supplies whatever holding torque the feedforward (if any) is missing.
    - Single axis, linearized at the target, the closed loop is third order:
          I_p s^3 + (kd + b) s^2 + (kp - U0 cos(tilt)) s + ki = 0
      stable (Routh-Hurwitz) for 0 < ki < (kd + b) (kp - U0 cos(tilt)) / I_p.
      This is a LOCAL limit: far from the target the motor saturates and the rod can
      fall at a smaller ki.
    - Anti-windup (conditional integration): while the command is saturated and the
      error would push it further into saturation, the integral is frozen.

    Stateful: the integral lives inside the object. simulate() and MujocoPendulum.run()
    call reset() at the start of every run, which restores initial_integral.
    kp in N*m/rad, ki in N*m/(rad*s), kd in N*m*s/rad, dt in s (the control period).
    """

    def __init__(self, kp: float, ki: float, kd: float, target, dt: float,
                 torque_limit: float, feedforward: PendulumParams | None = None,
                 anti_windup: bool = True, initial_integral=(0.0, 0.0)):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.target = np.asarray(target, dtype=float)
        self.torque_limit = torque_limit
        self.feedforward = feedforward
        self.anti_windup = anti_windup
        self.initial_integral = np.asarray(initial_integral, dtype=float)  # rad*s, warm start
        self.reset()

    def reset(self) -> None:
        self.integral = self.initial_integral.copy()  # rad*s

    def __call__(self, angles, rates, time):
        error = angles - self.target  # rad
        u_ff = np.zeros(2) if self.feedforward is None else gravity_torque(angles, self.feedforward)
        command = u_ff - self.kp * error - self.ki * self.integral - self.kd * rates  # N*m

        # integrate unless saturated AND the error would drive deeper into saturation
        saturated = np.abs(command) >= self.torque_limit
        pushing_further = np.sign(-self.ki * error) == np.sign(command)
        freeze = self.anti_windup & saturated & pushing_further
        self.integral = self.integral + np.where(freeze, 0.0, error * self.dt)
        return command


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


def pi_controller(kp: float, ki: float, target, dt: float, torque_limit: float,
                  feedforward: PendulumParams | None = None) -> PIDController:
    """PI about a target pose: a PID with kd = 0, kept as its own name for comparisons.

    u = u_ff(q) - kp e - ki z,   e = q - q_target,   z = integral of e dt

    Expected to FAIL on the inverted pendulum: single axis, linearized at the target,
        I_p s^3 + b s^2 + (kp - U0 cos(tilt)) s + ki = 0
    Only joint damping b fills the s^2 slot, so Routh-Hurwitz needs
        ki < b (kp - U0 cos(tilt)) / I_p     (about 0.6 N*m/(rad*s) for b = 0.04),
    and no ki > 0 works when b = 0. Without D nothing damps the motion.
    """
    return PIDController(kp, ki, 0.0, target, dt, torque_limit, feedforward=feedforward)
