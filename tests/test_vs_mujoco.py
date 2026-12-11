"""Full trajectories: hand model (RK4) against MuJoCo, row by row.

Tolerances were fixed before looking at results:
  - no Coulomb friction: 1e-6 rad (same equations, same integrator)
  - with Coulomb friction: 1e-3 rad (hand uses tanh smoothing, MuJoCo uses a
    frictionloss constraint, so the friction models differ)
"""
import numpy as np  # type: ignore
import pytest

from inverted_pendulum.control import (circle_reference, computed_torque_controller,
                                       constant_command, pd_controller)
from inverted_pendulum.kinematics import start_angles_from_tilt
from inverted_pendulum.mujoco_model import MujocoPendulum
from inverted_pendulum.params import DAMPED, DAMPED_WITH_FRICTION, FRICTIONLESS
from inverted_pendulum.simulate import simulate

START = start_angles_from_tilt(np.radians(5.0), np.radians(45.0))  # rad
TOL_EXACT, TOL_FRICTION = 1e-6, 1e-3  # rad


def max_angle_error(params, n_steps, controller=None, start=START, **kwargs):
    hand = simulate(start, n_steps, params, controller=controller, **kwargs)
    mj = MujocoPendulum(params).run(start, n_steps, controller=controller, **kwargs)
    assert len(hand["angles"]) == len(mj["angles"])
    return np.max(np.abs(hand["angles"] - mj["angles"]))


@pytest.mark.parametrize("params, tol", [(FRICTIONLESS, TOL_EXACT), (DAMPED, TOL_EXACT),
                                         (DAMPED_WITH_FRICTION, TOL_FRICTION)])
def test_free_fall(params, tol):
    assert max_angle_error(params, 3000, stop_below_horizontal=True) <= tol


def test_motor_saturation():
    # command +-5 N*m is clipped to +-3 N*m in both simulators
    assert max_angle_error(FRICTIONLESS, 500, constant_command([5.0, -5.0])) <= TOL_EXACT


@pytest.mark.parametrize("params, tol", [(FRICTIONLESS, TOL_EXACT), (DAMPED_WITH_FRICTION, TOL_FRICTION)])
def test_pd_balance(params, tol):
    assert max_angle_error(params, 3000, pd_controller(kp=9.81, kd=2.52)) <= tol


@pytest.mark.parametrize("params, tol", [(FRICTIONLESS, TOL_EXACT), (DAMPED_WITH_FRICTION, TOL_FRICTION)])
def test_computed_torque(params, tol):
    controller = computed_torque_controller(circle_reference(0.1, np.pi), kp=36.0, kd=12.0, params=params)
    assert max_angle_error(params, 3000, controller, start=np.zeros(2)) <= tol
