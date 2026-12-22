"""Equations of motion of the gimbal inverted pendulum (Euler-Lagrange).

    M(q) q_ddot + h(q, q_dot) + g(q) = tau

    q     = (q1, q2)          hinge angles (rad)
    M(q)  mass matrix          (kg*m^2)
    h     velocity coupling    (N*m), zero when the rod is at rest
    g(q)  gravity torques      (N*m), gradient of the potential energy
    tau   hinge torques        (N*m) = motor - viscous damping - Coulomb friction

Energy (derivation in docs/analysis.md):
    T = 1/2 (M11 q1_dot^2 + I_p q2_dot^2),   M11 = I_p cos^2 q2 + I_zz sin^2 q2
    U = U0 cos q1 cos q2,                     U0 = m g L / 2

The mass matrix is diagonal because the two hinge axes are perpendicular and the
rod is symmetric about its longitudinal axis.
"""
import numpy as np  # type: ignore

from .params import PendulumParams


def mass_matrix(angles: np.ndarray, params: PendulumParams) -> np.ndarray:
    """M(q) (kg*m^2), 2x2.

    M11 = I_p cos^2 q2 + I_zz sin^2 q2   (outer hinge sees a mix of both inertias)
    M22 = I_p                           (inner hinge always swings the rod across)
    """
    _, q2 = angles
    i_p, i_zz = params.pivot_inertia, params.axial_inertia
    m11 = i_p * np.cos(q2) ** 2 + i_zz * np.sin(q2) ** 2
    return np.array([[m11, 0.0], [0.0, i_p]])


def velocity_bias_torque(angles: np.ndarray, rates: np.ndarray, params: PendulumParams) -> np.ndarray:
    """h(q, q_dot) (N*m): Coriolis and centrifugal terms.

    h1 = (I_zz - I_p) sin(2 q2) q1_dot q2_dot
    h2 = -1/2 (I_zz - I_p) sin(2 q2) q1_dot^2
    """
    _, q2 = angles
    q1_dot, q2_dot = rates
    k = (params.axial_inertia - params.pivot_inertia) * np.sin(2.0 * q2)
    return np.array([k * q1_dot * q2_dot, -0.5 * k * q1_dot**2])


def gravity_torque(angles: np.ndarray, params: PendulumParams) -> np.ndarray:
    """g(q) = dU/dq (N*m), with U = U0 cos q1 cos q2.

    g1 = -U0 sin q1 cos q2
    g2 = -U0 cos q1 sin q2
    It is negative for positive angles: gravity pushes the tilt further (unstable).
    """
    q1, q2 = angles
    u0 = params.gravity_energy_scale
    return np.array([-u0 * np.sin(q1) * np.cos(q2), -u0 * np.cos(q1) * np.sin(q2)])


def friction_torque(rates: np.ndarray, params: PendulumParams) -> np.ndarray:
    """Joint loss torque (N*m): viscous plus smoothed Coulomb.

    tau_loss = -b q_dot - c tanh(q_dot / eps)
    tanh replaces sign(q_dot) so the right-hand side is smooth for RK4.
    """
    b, c, eps = params.viscous_damping, params.coulomb_friction, params.friction_smoothing_width
    return -b * rates - c * np.tanh(rates / eps)


def motor_torque(command: np.ndarray, params: PendulumParams) -> np.ndarray:
    """Motor output (N*m): gear * clip(command, -limit, +limit)."""
    limit = params.motor_torque_limit
    return params.motor_gear * np.clip(command, -limit, limit)


def forward_dynamics(angles: np.ndarray, rates: np.ndarray, command: np.ndarray,
                     params: PendulumParams) -> np.ndarray:
    """Hinge accelerations q_ddot (rad/s^2) from M q_ddot = tau - h - g."""
    tau = motor_torque(command, params) + friction_torque(rates, params)
    rhs = tau - velocity_bias_torque(angles, rates, params) - gravity_torque(angles, params)
    return np.linalg.solve(mass_matrix(angles, params), rhs)


def state_derivative(state: np.ndarray, command: np.ndarray, params: PendulumParams) -> np.ndarray:
    """First-order form for the integrator.

    state y = (q1, q2, q1_dot, q2_dot),   y_dot = (q1_dot, q2_dot, q1_ddot, q2_ddot)
    """
    angles, rates = state[:2], state[2:]
    return np.concatenate([rates, forward_dynamics(angles, rates, command, params)])


def total_energy(state: np.ndarray, params: PendulumParams) -> float:
    """E = T + U (J). Constant when there is no motor torque and no friction."""
    angles, rates = state[:2], state[2:]
    kinetic = 0.5 * rates @ mass_matrix(angles, params) @ rates
    q1, q2 = angles
    potential = params.gravity_energy_scale * np.cos(q1) * np.cos(q2)
    return float(kinetic + potential)
