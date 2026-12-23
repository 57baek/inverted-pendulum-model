"""MPC: plan ahead with the motor limit built in, act, then plan again.

Same linear model and same cost as lqr.py. The one difference is the constraint:

    x = (q - q*, q_dot)      u = u_eq + v      x_(k+1) = A x_k + B v_k

    minimize    sum_(k=1)^(N-1) x_k^T Q x_k  +  x_N^T P x_N  +  sum_(k=0)^(N-1) v_k^T R v_k
    subject to  -u_max <= u_eq + v_k <= u_max

Stack the states, X = F x_0 + G V, and the cost becomes a quadratic program in V alone:

    minimize  1/2 V^T H V + (f x_0)^T V,     H = 2 (G^T Q_bar G + R_bar),   f = 2 G^T Q_bar F

Only the first command is used. At the next update the plan is made again from the new state.
P comes from the discrete Riccati equation, so when no limit is active MPC equals LQR.
"""
import numpy as np  # type: ignore
import osqp  # type: ignore
import scipy.sparse as sparse  # type: ignore
from scipy.linalg import expm, solve_discrete_are  # type: ignore

from .lqr import bryson_weights, open_loop_matrices
from .params import TIME_STEP, PendulumParams


class MPCController:
    """MPC about a target pose, designed on `model` (which may differ from the plant).

    period is the time between plans (s), horizon the number of planned commands.
    Default: 40 commands of 20 ms, a 0.8 s look-ahead. Weights default to the LQR ones.
    Stateful: it holds each command until the next plan. reset() starts a new run.
    """

    def __init__(self, target_angles, model: PendulumParams, period: float = 0.02,
                 horizon: int = 40, q: np.ndarray = None, r: np.ndarray = None):
        limit = model.motor_torque_limit  # N*m
        if q is None or r is None:
            q, r = bryson_weights(0.1, 0.5, limit)
        self.target = np.asarray(target_angles, dtype=float)
        self.steps_per_plan = int(round(period / TIME_STEP))

        # exact discrete model for a command held over one period
        a, b, self.u_eq = open_loop_matrices(self.target, model)
        block = expm(np.block([[a, b], [np.zeros((2, 6))]]) * period)
        a, b = block[:4, :4], block[:4, 4:]
        q, r = q * period, r * period
        p = solve_discrete_are(a, b, q, r)
        self.unconstrained_gain = np.linalg.solve(r + b.T @ p @ b, b.T @ p @ a)

        # X = F x0 + G V
        powers = [np.linalg.matrix_power(a, i) for i in range(horizon + 1)]
        f_matrix = np.vstack(powers[1:])
        g_matrix = np.zeros((4 * horizon, 2 * horizon))
        for i in range(horizon):
            for j in range(i + 1):
                g_matrix[4 * i:4 * i + 4, 2 * j:2 * j + 2] = powers[i - j] @ b
        q_bar = np.kron(np.eye(horizon), q)
        q_bar[-4:, -4:] = p
        self.hessian = 2.0 * (g_matrix.T @ q_bar @ g_matrix + np.kron(np.eye(horizon), r))
        self.linear = 2.0 * g_matrix.T @ q_bar @ f_matrix
        self.lower = np.tile(-limit - self.u_eq, horizon)  # N*m, bounds on V
        self.upper = np.tile(limit - self.u_eq, horizon)

        self.solver = osqp.OSQP()
        self.solver.setup(sparse.csc_matrix(np.triu(self.hessian)), np.zeros(2 * horizon),
                          sparse.eye(2 * horizon, format="csc"), self.lower, self.upper,
                          verbose=False, eps_abs=1e-6, eps_rel=1e-6, max_iter=20000)
        self.reset()

    def reset(self) -> None:
        self.step = 0
        self.command = self.u_eq.copy()  # N*m

    def plan(self, angles, rates) -> np.ndarray:
        """The whole planned command sequence (N*m), shape (horizon, 2)."""
        x0 = np.concatenate([np.asarray(angles) - self.target, rates])
        self.solver.update(q=self.linear @ x0)
        return self.u_eq + self.solver.solve(raise_error=True).x.reshape(-1, 2)

    def __call__(self, angles, rates, time):
        if self.step % self.steps_per_plan == 0:
            self.command = self.plan(angles, rates)[0]
        self.step += 1
        return self.command
