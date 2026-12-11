"""Fixed-step integrators for y_dot = f(y).

The motor command is held constant over one step (zero-order hold), so the caller
passes f with the command already fixed, for example:
    rk4_step(lambda y: state_derivative(y, command, params), y, dt)
"""
from typing import Callable

import numpy as np  # type: ignore

Derivative = Callable[[np.ndarray], np.ndarray]


def euler_step(f: Derivative, y: np.ndarray, dt: float) -> np.ndarray:
    """Forward Euler, 1st order: y_next = y + dt f(y). Kept for the accuracy comparison."""
    return y + dt * f(y)


def rk4_step(f: Derivative, y: np.ndarray, dt: float) -> np.ndarray:
    """Classical Runge-Kutta, 4th order (global error O(dt^4)).

    k1 = f(y)
    k2 = f(y + dt/2 k1)
    k3 = f(y + dt/2 k2)
    k4 = f(y + dt k3)
    y_next = y + dt/6 (k1 + 2 k2 + 2 k3 + k4)
    """
    k1 = f(y)
    k2 = f(y + 0.5 * dt * k1)
    k3 = f(y + 0.5 * dt * k2)
    k4 = f(y + dt * k3)
    return y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
