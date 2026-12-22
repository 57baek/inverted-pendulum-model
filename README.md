# Inverted Pendulum: Hand-Derived Model Verified Against MuJoCo

[![tests](https://github.com/57baek/inverted-pendulum-model/actions/workflows/tests.yml/badge.svg)](https://github.com/57baek/inverted-pendulum-model/actions/workflows/tests.yml)

A rod balanced on two perpendicular motorized hinges, so it can fall in any direction. I derive the equations of motion by hand, check them against MuJoCo, and use the model to predict when controllers fail and why.

![3D view: without a controller the rod falls in three directions, with one it recovers from the same starts](docs/figures/gimbal_3d.gif)

Same three starts, 37 deg from upright. Without a controller, the rod falls a different way each time. With one, it recovers every time, just inside the 37.7 deg limit set by its 3 N·m motors ([result 3](#3-the-motor-sets-the-recovery-limit-not-the-controller)).

## Results

| Question | Predicted by hand | Simulated |
|---|---|---|
| How fast does a small tilt grow? | 3.8354 1/s | 3.8354 1/s |
| Where does PD settle with a 15 deg target? | 28.80 deg | 28.80 deg |
| What is the largest stable integral gain near the target? | 38.9 N·m/(rad·s) | stable at 95%, unstable at 105% |
| How far can the rod tip and still recover? | 37.7 deg | 37.7 deg with PD and with LQR |

Derivations: [docs/analysis.md](docs/analysis.md)

### 1. The hand model matches MuJoCo

![Free fall comparison](docs/figures/free_fall_vs_mujoco.png)

| Free fall from 5 deg | Largest angle error | Tolerance |
|---|---|---|
| Frictionless | 2.2e-16 rad | 1e-6 rad |
| Viscous damping | 2.2e-16 rad | 1e-6 rad |
| Damping and Coulomb friction | 4.1e-4 rad | 1e-3 rad |

The first two agree to rounding error because both sides solve the same equations with RK4 and the same time step. The friction case differs because MuJoCo treats Coulomb friction as a constraint, while my model smooths it.

### 2. The same gains, five different outcomes

![PI falls, PD misses the target, PID holds it](docs/figures/controllers.gif)

![Controller comparison](docs/figures/controller_comparison.png)

P and PI fall because nothing damps the swing. PD is stable but stops at 28.8 deg, where its torque balances gravity. Gravity compensation removes the error using the model; PID removes it without one, but overshoots first.

### 3. The motor sets the recovery limit, not the controller

![Recovery limit](docs/figures/recovery_limit.png)

For a tilt about one hinge, LQR recovers faster than PD, but both fail at the same boundary: the one where 3 N·m can no longer beat gravity. A better controller would not help here. A stronger motor would.

## Limitations

- Simulation only. MuJoCo is an independent check of the equations, not of a real rod.
- Sensors are perfect: no noise, delay or quantization.
- The motor is an ideal torque source with a limit. It has no electrical dynamics, gearbox or heating.
- The recovery limit is derived for a tilt about one hinge. Diagonal tilts can recover from further, because both motors help.

## Run it

```bash
git clone https://github.com/57baek/inverted-pendulum-model.git
cd inverted-pendulum-model
conda env create -f environment.yml
conda activate inverted-pendulum
pip install -e .
pytest
python scripts/check_predictions.py
```

| Script | Output |
|---|---|
| `scripts/check_predictions.py` | Predicted and simulated values |
| `scripts/free_fall_vs_mujoco.py` | Figure 1 |
| `scripts/controller_comparison.py` | Figure 2 |
| `scripts/recovery_limit.py` | Figure 3 |
| `scripts/make_3d_animation.py` | 3D animation at the top |
| `scripts/make_animation.py` | PI, PD and PID animation |

## Layout

```
src/inverted_pendulum/   model, integrators, controllers, MuJoCo reference
scripts/                 one script per result, shared style in figstyle.py
tests/                   equations, MuJoCo match, energy, predictions
docs/                    analysis and figures
```
