"""Checks of the hand-derived equations at single states (no simulation)."""
import numpy as np  # type: ignore
import pytest

from inverted_pendulum.dynamics import (forward_dynamics, gravity_torque, mass_matrix,
                                        velocity_bias_torque)
from inverted_pendulum.kinematics import rod_axis, start_angles_from_tilt
from inverted_pendulum.mujoco_model import MujocoPendulum
from inverted_pendulum.params import FRICTIONLESS

P = FRICTIONLESS
RNG = np.random.default_rng(0)
RANDOM_STATES = [(RNG.uniform(-1.2, 1.2, 2), RNG.uniform(-3.0, 3.0, 2)) for _ in range(20)]


def test_derived_constants():
    assert P.pivot_inertia == pytest.approx(1.0 / 3.0 + 1e-4)     # kg*m^2, m L^2 / 3 + m r^2 / 4
    assert P.axial_inertia == pytest.approx(2e-4)                 # kg*m^2
    assert P.gravity_energy_scale == pytest.approx(4.905)         # J
    assert P.unstable_growth_rate == pytest.approx(3.8354, abs=1e-4)  # 1/s


@pytest.mark.parametrize("angles, rates", RANDOM_STATES)
def test_mass_matrix_symmetric_positive_definite(angles, rates):
    m = mass_matrix(angles, P)
    assert np.allclose(m, m.T)
    assert np.all(np.linalg.eigvalsh(m) > 0)


def test_known_values():
    # hand-computed reference values
    assert mass_matrix(np.array([0.0, 0.8]), P)[0, 0] == pytest.approx(0.161952, abs=1e-6)
    q, q_dot = np.array([0.5, 0.8]), np.array([1.0, 2.0])
    bias = velocity_bias_torque(q, q_dot, P) + gravity_torque(q, P)
    assert np.allclose(bias, [-2.304546, -2.921344], atol=1e-5)


@pytest.mark.parametrize("angles, rates", RANDOM_STATES)
def test_matches_mujoco_at_random_states(angles, rates):
    mj_mass, mj_bias = MujocoPendulum(P).mass_matrix_and_bias(angles, rates)
    assert np.allclose(mass_matrix(angles, P), mj_mass, atol=1e-12)
    bias = velocity_bias_torque(angles, rates, P) + gravity_torque(angles, P)
    assert np.allclose(bias, mj_bias, atol=1e-10)


def test_start_angles_and_first_acceleration():
    q0 = start_angles_from_tilt(np.radians(5.0), np.radians(45.0))
    expected_axis = [np.sin(np.radians(5)) * np.cos(np.radians(45)),
                     np.sin(np.radians(5)) * np.sin(np.radians(45)),
                     np.cos(np.radians(5))]
    assert np.allclose(rod_axis(q0), expected_axis, atol=1e-12)
    assert np.allclose(q0, [-0.0618, 0.0617], atol=1e-4)
    q_ddot = forward_dynamics(q0, np.zeros(2), np.zeros(2), P)
    assert np.allclose(q_ddot, [-0.910, 0.905], atol=1e-3)
