"""Checks that use only the hand model: energy, equilibrium, closed-loop theory."""
import numpy as np  # type: ignore

from inverted_pendulum.control import (circle_reference, computed_torque_controller,
                                       hold_command, pd_controller)
from inverted_pendulum.kinematics import start_angles_from_tilt
from inverted_pendulum.params import DAMPED, FRICTIONLESS
from inverted_pendulum.simulate import simulate

START = start_angles_from_tilt(np.radians(5.0), np.radians(45.0))  # rad


def test_energy_conserved_without_losses():
    run = simulate(START, 3000, FRICTIONLESS, stop_below_horizontal=True)
    assert np.ptp(run["energy"]) < 1e-8  # J


def test_energy_loss_equals_damping_work():
    # dE/dt = -b |q_dot|^2, so E_end - E_0 = -integral of b |q_dot|^2 dt
    run = simulate(START, 3000, DAMPED, stop_below_horizontal=True)
    power = DAMPED.viscous_damping * np.sum(run["rates"] ** 2, axis=1)  # W
    damping_work = np.trapezoid(power, run["time"])  # J
    # residual is about 1e-6 J, set by the trapezoid rule at 1 ms (energy scale is 4.9 J)
    assert abs((run["energy"][-1] - run["energy"][0]) + damping_work) < 1e-5


def test_hold_torque_keeps_rod_still():
    run = simulate(START, 3000, FRICTIONLESS, controller=hold_command(START, FRICTIONLESS))
    assert np.max(np.abs(run["angles"] - START)) < 1e-8  # rad


def test_pd_brings_rod_upright():
    run = simulate(START, 3000, FRICTIONLESS, controller=pd_controller(kp=9.81, kd=2.52))
    assert np.max(np.abs(run["angles"][-1])) < 1e-4  # rad after 3 s


def test_computed_torque_error_follows_theory():
    # error ODE e_ddot + 2 w e_dot + w^2 e = 0 (critically damped) gives
    # e(t) = (e0 + (e_dot0 + w e0) t) exp(-w t)
    w = 6.0  # 1/s
    ref = circle_reference(0.1, np.pi)
    run = simulate(np.zeros(2), 3000, FRICTIONLESS,
                   controller=computed_torque_controller(ref, kp=w**2, kd=2 * w, params=FRICTIONLESS))
    e0, e_dot0 = np.zeros(2) - ref(0.0)[0], np.zeros(2) - ref(0.0)[1]
    t = run["time"][:, None]
    theory = (e0 + (e_dot0 + w * e0) * t) * np.exp(-w * t)
    error = run["angles"] - np.array([ref(ti)[0] for ti in run["time"]])
    assert np.max(np.abs(error - theory)) < 1e-3  # rad (torque is held over each 1 ms step)
