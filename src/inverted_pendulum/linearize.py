"""Equilibria and linearization, for any controller without internal state.

Used by the stability analysis in docs/analysis.md and by the LQR design.

    state y = (q1, q2, q1_dot, q2_dot),   y_dot = f(y, u)

Equilibrium: y_dot = 0 with q_dot = 0, i.e. forward_dynamics(q, 0, u(q, 0)) = 0.
Linearization: y_dot ~ A (y - y_eq), with A = d f / d y at the equilibrium.
The equilibrium is stable when every eigenvalue of A has a negative real part.
With Coulomb friction on, the tanh term adds a steep slope c / eps at q_dot = 0,
so analyze with FRICTIONLESS or DAMPED parameters.
"""
import numpy as np  # type: ignore
from scipy.optimize import fsolve  # type: ignore

from .control import Controller
from .dynamics import forward_dynamics, state_derivative
from .params import PendulumParams


def numerical_jacobian(f, x: np.ndarray, step: float = 1e-6) -> np.ndarray:
    """J_ij = d f_i / d x_j by central differences, error O(step^2)."""
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(x.size):
        dx = np.zeros_like(x)
        dx[j] = step
        columns.append((f(x + dx) - f(x - dx)) / (2.0 * step))
    return np.column_stack(columns)


def closed_loop_derivative(controller: Controller, params: PendulumParams):
    """y -> y_dot with the controller evaluated continuously at the current state
    (the zero-order hold over one 1 ms step is ignored, which is fine for analysis)."""
    def f(state):
        command = np.zeros(2) if controller is None else controller(state[:2], state[2:], 0.0)
        return state_derivative(state, command, params)
    return f


def find_equilibrium(controller: Controller, guess, params: PendulumParams) -> np.ndarray:
    """Angles q_eq (rad) where the rod can rest: q_ddot(q, 0, u(q, 0)) = 0.

    Solved with Newton-type iteration (scipy fsolve), starting from `guess` (rad).
    For PD at a tilted target this is NOT the target (steady-state error).
    """
    def acceleration_at_rest(angles):
        command = np.zeros(2) if controller is None else controller(angles, np.zeros(2), 0.0)
        return forward_dynamics(angles, np.zeros(2), command, params)
    angles, info, ok, message = fsolve(acceleration_at_rest, np.asarray(guess, dtype=float),
                                       full_output=True, xtol=1e-12)
    if ok != 1:
        raise RuntimeError(f"no equilibrium found: {message}")
    return angles


def closed_loop_matrix(controller: Controller, equilibrium_angles, params: PendulumParams) -> np.ndarray:
    """A = d y_dot / d y (4x4) at the equilibrium (angles, rates = 0)."""
    state = np.concatenate([np.asarray(equilibrium_angles, dtype=float), np.zeros(2)])
    return numerical_jacobian(closed_loop_derivative(controller, params), state)
