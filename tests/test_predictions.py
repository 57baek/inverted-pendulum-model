"""Formulas from docs/analysis.md against the nonlinear simulation."""
import numpy as np  # type: ignore
import pytest

from inverted_pendulum.control import (PIDController, gravity_compensated_pd, pd_controller,
                                       pi_controller)
from inverted_pendulum.linearize import closed_loop_matrix, find_equilibrium
from inverted_pendulum.lqr import lqr_controller
from inverted_pendulum.mujoco_model import MujocoPendulum
from inverted_pendulum.params import DAMPED, FRICTIONLESS, TIME_STEP, PendulumParams
from inverted_pendulum.simulate import simulate

KP, KD = 9.81, 2.52  # N*m/rad, N*m*s/rad
TARGET = np.radians([15.0, 0.0])  # rad
LIMIT = DAMPED.motor_torque_limit  # N*m
U0, I_P = DAMPED.gravity_energy_scale, DAMPED.pivot_inertia  # J, kg*m^2


def test_upright_eigenvalues_are_plus_minus_growth_rate():
    eigenvalues = np.sort(np.linalg.eigvals(closed_loop_matrix(None, [0, 0], FRICTIONLESS)).real)
    rate = FRICTIONLESS.unstable_growth_rate
    assert np.allclose(eigenvalues, [-rate, -rate, rate, rate], atol=1e-6)


def test_small_fall_follows_cosh():
    start = np.array([1e-4, 0.0])  # rad
    run = simulate(start, 1000, FRICTIONLESS)
    theory = start[0] * np.cosh(FRICTIONLESS.unstable_growth_rate * run["time"])
    assert np.max(np.abs(run["angles"][:, 0] / theory - 1)) < 1e-4


def test_pd_settles_where_motor_balances_gravity():
    pd = pd_controller(KP, KD, TARGET)
    predicted = find_equilibrium(pd, TARGET, DAMPED)[0]
    assert KP * (predicted - TARGET[0]) == pytest.approx(U0 * np.sin(predicted))
    run = simulate(np.zeros(2), 6000, DAMPED, controller=pd)
    assert run["angles"][-1, 0] == pytest.approx(predicted, abs=1e-5)
    assert np.degrees(predicted) == pytest.approx(28.80, abs=0.01)


def test_gravity_compensation_reaches_target():
    run = simulate(np.zeros(2), 6000, DAMPED, controller=gravity_compensated_pd(KP, KD, TARGET, DAMPED))
    assert np.allclose(run["angles"][-1], TARGET, atol=1e-5)


def test_pid_reaches_target():
    pid = PIDController(KP, 10.0, KD, TARGET, TIME_STEP, LIMIT)
    run = simulate(np.zeros(2), 15000, DAMPED, controller=pid)
    assert np.allclose(run["angles"][-1], TARGET, atol=1e-3)


@pytest.mark.parametrize("mass", [1.0, 1.1])
def test_pid_with_gravity_compensation_corrects_a_wrong_mass(mass):
    # the model says 1 kg. Plain PID falls when the rod is 10% heavier
    rod = PendulumParams(mass=mass, viscous_damping=DAMPED.viscous_damping)
    pid = PIDController(KP, 10.0, KD, TARGET, TIME_STEP, LIMIT, feedforward=DAMPED)
    run = simulate(np.zeros(2), 15000, rod, controller=pid)
    assert np.allclose(run["angles"][-1], TARGET, atol=1e-3)


@pytest.mark.parametrize("feedforward, missing", [(None, U0 * np.sin(TARGET[0])), (DAMPED, 0.0)])
def test_net_overshoot_area_is_missing_torque_over_ki(feedforward, missing):
    # at rest on the target the integral alone supplies the missing torque: ki z = missing
    pid = PIDController(KP, 10.0, KD, TARGET, TIME_STEP, LIMIT, feedforward=feedforward)
    run = simulate(np.zeros(2), 20000, DAMPED, controller=pid)
    area = np.sum(run["angles"][:, 0] - TARGET[0]) * TIME_STEP  # rad*s
    assert area == pytest.approx(missing / 10.0, abs=5e-4)


@pytest.mark.parametrize("fraction, stable", [(0.95, True), (1.05, False)])
def test_integral_gain_limit(fraction, stable):
    # start 0.1 deg from the target with the integral already holding the rod,
    # so the motion stays in the range where the linear formula applies
    ki = fraction * (KD + DAMPED.viscous_damping) * (KP - U0 * np.cos(TARGET[0])) / I_P
    pid = PIDController(KP, ki, KD, TARGET, TIME_STEP, LIMIT,
                        initial_integral=[U0 * np.sin(TARGET[0]) / ki, 0.0])
    run = simulate(TARGET + np.radians([0.1, 0.0]), 8000, DAMPED, controller=pid)
    error = np.abs(run["angles"][:, 0] - TARGET[0])
    assert (error[-2000:].max() < error[2000:4000].max()) == stable


def test_pi_falls():
    pi = pi_controller(KP, 10.0, TARGET, TIME_STEP, LIMIT)
    assert simulate(np.zeros(2), 3000, DAMPED, controller=pi, stop_below_horizontal=True)["tip_height"][-1] < 0


@pytest.mark.parametrize("controller", [pd_controller(KP, KD), lqr_controller([0, 0], FRICTIONLESS)])
def test_motor_limit_sets_recoverable_tilt(controller):
    # at rest on one hinge: recoverable only if U0 sin(tilt) < motor limit
    critical = np.arcsin(LIMIT / U0)
    for tilt, recovers in [(critical - np.radians(0.5), True), (critical + np.radians(0.5), False)]:
        run = simulate([tilt, 0.0], 5000, FRICTIONLESS, controller=controller, stop_below_horizontal=True)
        assert (run["tip_height"][-1] > 0) == recovers


@pytest.mark.parametrize("controller", [lqr_controller([0, 0], FRICTIONLESS),
                                        PIDController(KP, 10.0, KD, TARGET, TIME_STEP, LIMIT)])
def test_lqr_and_pid_match_mujoco(controller):
    start = np.radians([5.0, -3.0])
    hand = simulate(start, 3000, DAMPED, controller=controller)
    mj = MujocoPendulum(DAMPED).run(start, 3000, controller=controller)
    assert np.max(np.abs(hand["angles"] - mj["angles"])) < 1e-6
