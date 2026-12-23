"""MPC: equal to LQR without limits, optimal with them, and able to do what LQR cannot."""
import numpy as np  # type: ignore
from scipy.optimize import lsq_linear  # type: ignore

from inverted_pendulum.lqr import lqr_controller
from inverted_pendulum.mpc import MPCController
from inverted_pendulum.mujoco_model import MujocoPendulum
from inverted_pendulum.params import DAMPED
from inverted_pendulum.simulate import simulate

LIMIT = DAMPED.motor_torque_limit  # N*m


def test_equals_lqr_when_no_limit_is_active():
    mpc = MPCController([0.0, 0.0], DAMPED)
    x = np.array([0.02, -0.01, 0.05, 0.03])  # rad, rad/s, small enough to stay below 3 N*m
    assert np.allclose(mpc.plan(x[:2], x[2:])[0], -mpc.unconstrained_gain @ x, atol=1e-4)


def test_plan_matches_an_independent_solver():
    # 1/2 V^T H V + g^T V = 1/2 |C V + C^-T g|^2 + constant, with H = C^T C
    mpc = MPCController(np.radians([30.0, 0.0]), DAMPED)
    x = np.array([np.radians(-30.0), 0.0, 0.0, 0.0])
    v = (mpc.plan(mpc.target + x[:2], x[2:]) - mpc.u_eq).ravel()
    c = np.linalg.cholesky(mpc.hessian).T
    other = lsq_linear(c, -np.linalg.solve(c.T, mpc.linear @ x), (mpc.lower, mpc.upper), tol=1e-12)

    def cost(plan):
        return 0.5 * plan @ mpc.hessian @ plan + mpc.linear @ x @ plan

    assert np.max(np.abs(mpc.u_eq[0] + v[::2])) > LIMIT - 1e-3  # the limit really is active here
    assert np.allclose(v[:2], other.x[:2], atol=1e-3)  # N*m, the command that gets used
    assert abs(cost(v) / cost(other.x) - 1.0) < 1e-6


def test_reaches_a_steep_target_where_lqr_falls():
    target = np.radians([35.0, 0.0])
    lqr = simulate(np.zeros(2), 4000, DAMPED, controller=lqr_controller(target, DAMPED),
                   stop_below_horizontal=True)
    mpc = simulate(np.zeros(2), 4000, DAMPED, controller=MPCController(target, DAMPED))
    assert lqr["tip_height"][-1] < 0
    assert np.allclose(mpc["angles"][-1], target, atol=1e-3)
    assert np.max(np.abs(mpc["command"])) <= LIMIT + 1e-4


def test_matches_mujoco():
    mpc = MPCController(np.radians([20.0, -10.0]), DAMPED)
    hand = simulate(np.zeros(2), 2000, DAMPED, controller=mpc)
    mujoco = MujocoPendulum(DAMPED).run(np.zeros(2), 2000, controller=mpc)
    assert np.max(np.abs(hand["angles"] - mujoco["angles"])) < 1e-6
