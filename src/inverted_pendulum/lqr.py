"""LQR: optimal linear feedback around an equilibrium pose.

Linearize the plant at the target pose q*, with the holding torque u_eq = g(q*):

    x = (q - q*, q_dot)                      deviation state (rad, rad/s)
    x_dot ~ A x + B (u - u_eq)               A = df/dy (4x4), B = df/du (4x2)

LQR picks the gain K that minimizes

    J = integral of ( x^T Q x + (u - u_eq)^T R (u - u_eq) ) dt

The answer is u = u_eq - K x with K = R^-1 B^T P, where P solves the
continuous-time algebraic Riccati equation

    A^T P + P A - P B R^-1 B^T P + Q = 0.

Compared with PD: PD gains are chosen by hand; LQR gains come out of the cost,
and K couples both hinges automatically when the pose couples them.
"""
import numpy as np  # type: ignore
from scipy.linalg import solve_continuous_are  # type: ignore

from .control import Controller
from .dynamics import gravity_torque, state_derivative
from .linearize import numerical_jacobian
from .params import PendulumParams


def open_loop_matrices(target_angles, params: PendulumParams):
    """A (4x4) and B (4x2) at rest at q*, with the motor holding u_eq = g(q*).

    Linearize with params that have no Coulomb friction: the tanh term has slope
    c / eps at q_dot = 0, which is not a meaningful linear damping.
    """
    target_angles = np.asarray(target_angles, dtype=float)
    state_eq = np.concatenate([target_angles, np.zeros(2)])
    u_eq = gravity_torque(target_angles, params)  # N*m
    a = numerical_jacobian(lambda y: state_derivative(y, u_eq, params), state_eq)
    b = numerical_jacobian(lambda u: state_derivative(state_eq, u, params), u_eq)
    return a, b, u_eq


def bryson_weights(max_angle: float, max_rate: float, max_torque: float):
    """Bryson's rule: weight each quantity by 1 / (largest acceptable value)^2.

    max_angle in rad, max_rate in rad/s, max_torque in N*m.
    """
    q = np.diag([1 / max_angle**2] * 2 + [1 / max_rate**2] * 2)
    r = np.diag([1 / max_torque**2] * 2)
    return q, r


def lqr_gain(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """K = R^-1 B^T P from the continuous algebraic Riccati equation (2x4)."""
    p = solve_continuous_are(a, b, q, r)
    return np.linalg.solve(r, b.T @ p)


def lqr_controller(target_angles, model: PendulumParams, q: np.ndarray = None,
                   r: np.ndarray = None) -> Controller:
    """u = u_eq - K (q - q*, q_dot), designed on `model` (which may differ from the plant).

    Default weights (Bryson): 0.1 rad angle, 0.5 rad/s rate, 3 N*m torque.
    With these, a 5 deg start stays below the 3 N*m motor limit (peak about 2.2 N*m).
    The controller exposes .gain (K) and .closed_loop_eigenvalues for analysis.
    """
    if q is None or r is None:
        q, r = bryson_weights(0.1, 0.5, model.motor_torque_limit)
    target_angles = np.asarray(target_angles, dtype=float)
    a, b, u_eq = open_loop_matrices(target_angles, model)
    k = lqr_gain(a, b, q, r)

    def controller(angles, rates, time):
        x = np.concatenate([angles - target_angles, rates])
        return u_eq - k @ x

    controller.gain = k
    controller.closed_loop_eigenvalues = np.linalg.eigvals(a - b @ k)
    return controller
