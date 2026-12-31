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
| How far does PID overshoot, as a net area over time? | 7.27 deg·s | 7.29 deg·s |
| How far can the rod tip and still recover? | 37.7 deg | 37.7 deg with PD and with LQR |
| How steep a target can it move to and hold? | 37.7 deg | 37 deg with MPC, 33 with LQR, 17 with PID (same motor) |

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

For a tilt about one hinge, LQR recovers faster than PD, but both fail at the same boundary: the one where 3 N·m can no longer beat gravity. For recovering, a better controller would not help. For *moving to* a steep target it does, which is the next result.

### 4. P, PI, PD, PID, LQR and MPC: what each step adds

![Controller analysis](docs/figures/controller_analysis.png)

Eight controllers, one motor. Each starts upright and moves to a tilted target.

| Controller | Error at 15 deg | Settles in | Error if the rod is 10% heavier | Steepest target without a fall | What it adds |
|---|---|---|---|---|---|
| P | falls | | falls | 7 deg | reacts to the error |
| PI | falls | | falls | none | memory, but no damping |
| PD | 13.8 deg | never | 16.4 deg | 19 deg | damping |
| PD + gravity | 0.0 deg | 0.97 s | 0.8 deg | 30 deg | the model's holding torque |
| PID | 0.0 deg | 4.6 s | falls | 17 deg | learns the holding torque, but swings far past the target first |
| PID + gravity | 0.0 deg | 2.0 s | 0.0 deg | 25 deg | the model gives most of the torque, the integral fixes what the model gets wrong |
| LQR | 0.0 deg | 0.76 s | 0.2 deg | 33 deg | gains chosen by minimizing a cost |
| MPC | 0.0 deg | 0.76 s | 0.3 deg | 37 deg | the motor limit, known in advance |

**Why combine a model with an integral?** Gravity compensation is fast but trusts the model. The integral trusts nothing but has to learn everything from the error. Together, the integral only learns the model's mistake: the overshoot drops from 14.4 to 4.2 deg, and a 10% heavier rod no longer matters. The price is 5 deg of reach compared with PD + gravity, because the integral still builds up during the move.

LQR and MPC use the same model and the same cost, and below the motor limit they behave the same. Near it, LQR asks for torque the motor does not have, brakes slightly too late and cannot stop. MPC plans within the limit.

**Is LQR just tuned badly?** Partly. A slower LQR also reaches 37 deg, but it gives up speed. MPC does not have to choose:

| Tuning | LQR settles in | LQR steepest | MPC settles in | MPC steepest |
|---|---|---|---|---|
| Fast | 0.58 s | 19 deg | 0.34 s | 37 deg |
| Default | 0.76 s | 33 deg | 0.76 s | 37 deg |
| Slow | 1.98 s | 37 deg | 1.98 s | 37 deg |

## Limitations

- Simulation only. MuJoCo is an independent check of the equations, not of a real rod.
- Sensors are perfect: no noise, delay or quantization.
- PD + gravity, LQR and MPC all rely on the model. With a 10% heavier rod they miss by 0.2 to 0.8 deg, and none of them corrects it. PID + gravity does, but it is slower and falls at steep targets.
- P, PI, PD, PID and the two gravity versions share one hand-picked set of gains. Other gains would change their numbers.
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
| `scripts/controller_analysis.py` | Figure 4 and both controller tables |
| `scripts/make_3d_animation.py` | 3D animation at the top |
| `scripts/make_animation.py` | PI, PD and PID animation |

## Layout

```
src/inverted_pendulum/   model, integrators, controllers, MuJoCo reference
scripts/                 one script per result, shared style in figstyle.py
tests/                   equations, MuJoCo match, energy, predictions
docs/                    analysis and figures
```

## Related

- [actuator-model](https://github.com/57baek/actuator-model): a motor and gearbox model, calibrated from noisy data
- [pendulum-motion-planning](https://github.com/57baek/pendulum-motion-planning): RRT and trajectory optimization within real motor limits
- [pendulum-ros2-flight-recorder](https://github.com/57baek/pendulum-ros2-flight-recorder): the rod in ROS 2, with sensor faults found from the log alone
