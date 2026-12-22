"""Every prediction in docs/analysis.md next to the simulated value.

Run from anywhere:  python scripts/check_predictions.py
"""
import numpy as np  # type: ignore

from inverted_pendulum.control import PIDController, gravity_compensated_pd, pd_controller
from inverted_pendulum.linearize import find_equilibrium
from inverted_pendulum.params import DAMPED, FRICTIONLESS, TIME_STEP, PendulumParams
from inverted_pendulum.simulate import simulate

KP, KD = 9.81, 2.52  # N*m/rad, N*m*s/rad
TARGET = np.radians([15.0, 0.0])  # rad
U0, I_P, B = DAMPED.gravity_energy_scale, DAMPED.pivot_inertia, DAMPED.viscous_damping

# ---------------------------------------------------------------------------
# STEP 1: growth rate of a small tilt
# What we have: I_p q_ddot = U0 q near upright, so q = q0 cosh(Omega t)
# What we want: Omega measured from the nonlinear simulation
# Why: it checks the linearization
#   Omega = arccosh(q(t) / q0) / t
# ---------------------------------------------------------------------------
q0 = 1e-4  # rad
run = simulate([q0, 0.0], 1000, FRICTIONLESS)
measured = np.arccosh(run["angles"][-1, 0] / q0) / run["time"][-1]
print(f"growth rate:         predicted {FRICTIONLESS.unstable_growth_rate:.4f} 1/s, simulated {measured:.4f} 1/s")

# ---------------------------------------------------------------------------
# STEP 2: where PD settles
# What we have: at rest, kp (q - q_target) = U0 sin q
# What we want: the settling angle for a 15 deg target
# Why: it explains the PD error in the controller comparison
# ---------------------------------------------------------------------------
pd = pd_controller(KP, KD, TARGET)
predicted = np.degrees(find_equilibrium(pd, TARGET, DAMPED)[0])
measured = np.degrees(simulate(np.zeros(2), 6000, DAMPED, controller=pd)["angles"][-1, 0])
print(f"PD settling angle:   predicted {predicted:.2f} deg, simulated {measured:.2f} deg")

# ---------------------------------------------------------------------------
# STEP 3: largest stable integral gain
# What we have: I_p s^3 + (kd + b) s^2 + (kp - U0 cos q_target) s + ki = 0
# What we want: does the error shrink just below the limit and grow just above it?
# Why: Routh-Hurwitz gives ki < (kd + b) (kp - U0 cos q_target) / I_p, near the target only
# ---------------------------------------------------------------------------
ki_max = (KD + B) * (KP - U0 * np.cos(TARGET[0])) / I_P  # N*m/(rad*s)
for fraction in (0.95, 1.05):
    ki = fraction * ki_max
    pid = PIDController(KP, ki, KD, TARGET, TIME_STEP, DAMPED.motor_torque_limit,
                        initial_integral=[U0 * np.sin(TARGET[0]) / ki, 0.0])
    run = simulate(TARGET + np.radians([0.1, 0.0]), 8000, DAMPED, controller=pid)
    error = np.abs(run["angles"][:, 0] - TARGET[0])
    trend = "grows" if error[-2000:].max() > error[2000:4000].max() else "shrinks"
    print(f"PID limit {ki_max:.1f}:      ki = {fraction:.2f} x limit, error {trend}")
cold = PIDController(KP, 0.8 * ki_max, KD, TARGET, TIME_STEP, DAMPED.motor_torque_limit)
fell = simulate(np.zeros(2), 10000, DAMPED, controller=cold, stop_below_horizontal=True)["tip_height"][-1] < 0
print(f"PID from upright:    ki = 0.80 x limit, {'falls' if fell else 'recovers'} (the limit is local)")

# ---------------------------------------------------------------------------
# STEP 4: effect of a wrong mass in gravity compensation
# What we have: the controller assumes 1.0 kg, the real rod is 10% heavier
# What we want: the steady error at a 15 deg target
# Why: it shows how a parameter error becomes a position error
#   kp e = (U0_real - U0_model) sin(q_target + e)
# ---------------------------------------------------------------------------
heavy = PendulumParams(mass=1.1, viscous_damping=B)
controller = gravity_compensated_pd(KP, KD, TARGET, DAMPED)
predicted = np.degrees(find_equilibrium(controller, TARGET, heavy)[0]) - 15.0
measured = np.degrees(simulate(np.zeros(2), 8000, heavy, controller=controller)["angles"][-1, 0]) - 15.0
print(f"10% mass error:      predicted {predicted:.2f} deg, simulated {measured:.2f} deg")
