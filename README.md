# Inverted Pendulum: Hand-Derived 2-DOF Model Verified Against MuJoCo

![tests](https://github.com/57baek/inverted-pendulum-model/actions/workflows/tests.yml/badge.svg)

A rigid rod balanced upright on a two-hinge gimbal (two perpendicular hinges), so it can fall in any direction. The equations of motion are derived by hand with Euler-Lagrange, simulated with RK4, and verified against MuJoCo. The system is controlled with PD and computed-torque control, and analyzed for stability, accuracy and identifiability.

> Work in progress: sections are filled in as each result is verified. Done so far: model, simulation, MuJoCo verification, control. Next: stability, accuracy and identifiability analyses.

![Free fall: hand model vs MuJoCo](docs/figures/free_fall_vs_mujoco.png)

## Results at a glance

All numbers come from `pytest` and the scripts in `scripts/`. Tolerances were fixed before running.

| Check | Result | Tolerance |
|---|---|---|
| Mass matrix vs MuJoCo, 20 random states | 1.7e-16 kg·m² | 1e-12 kg·m² |
| Coriolis + gravity torques vs MuJoCo, 20 random states | 8.9e-16 N·m | 1e-10 N·m |
| Free fall, frictionless (max angle error) | 4.4e-16 rad | 1e-6 rad |
| Free fall, viscous damping | 8.9e-16 rad | 1e-6 rad |
| Free fall, damping + Coulomb friction | 4.1e-4 rad | 1e-3 rad |
| PD balance with friction, hand vs MuJoCo | 9.1e-4 rad | 1e-3 rad |
| Computed-torque tracking with friction, hand vs MuJoCo | 7.5e-5 rad | 1e-3 rad |
| Energy drift, frictionless fall | 3.6e-10 J | 1e-8 J |
| Energy lost = damping work | 9.6e-7 J residual | 1e-5 J |
| Computed-torque error vs analytic error curve | 1.5e-4 rad | 1e-3 rad |

The friction cases use a looser tolerance on purpose: the hand model smooths Coulomb friction with tanh, while MuJoCo enforces it as a constraint, so the two friction models differ slightly.

## Concepts demonstrated

| Concept | Where | Evidence |
|---|---|---|
| Lagrangian mechanics, mass matrix, Coriolis and gravity terms | `src/inverted_pendulum/dynamics.py` | Matches MuJoCo to machine precision |
| Rigid body inertia (parallel-axis theorem, inertia tensor) | `src/inverted_pendulum/params.py` | Mass matrix match |
| Forward kinematics with rotation matrices | `src/inverted_pendulum/kinematics.py` | Rod axis test |
| Numerical integration (RK4, zero-order hold) | `src/inverted_pendulum/integrators.py`, `simulate.py` | Row-by-row match with MuJoCo |
| Friction modeling (viscous, smoothed Coulomb) | `dynamics.py` | Free fall stages B and C |
| Energy methods | `tests/test_physics_checks.py` | Conservation and damping work |
| PD control and closed-loop stability | `src/inverted_pendulum/control.py` | ζ = 1.00, rod returns upright |
| Computed torque (feedback linearization) | `control.py` | Error follows the analytic curve |
| Verification against an independent simulator | `src/inverted_pendulum/mujoco_model.py`, `tests/` | 57 passing tests, CI |

## Quickstart

```bash
mamba env create -f environment.yml
conda activate inverted-pendulum
pip install -e . && pytest
python scripts/compare_mujoco.py
python scripts/control_demo.py
```

## Repository map

```
inverted-pendulum-model/
├── src/inverted_pendulum/
│   ├── params.py          physical parameters and derived constants
│   ├── kinematics.py      rod direction from hinge angles
│   ├── dynamics.py        M(q), h, g, friction, motor, forward dynamics, energy
│   ├── integrators.py     Euler and RK4
│   ├── control.py         PD, gravity hold, computed torque
│   ├── simulate.py        hand simulator (RK4 on the hand model)
│   └── mujoco_model.py    MuJoCo reference model (used only for checking)
├── scripts/               one script per result, saves figures
├── analyses/              stability, accuracy, identifiability (next)
├── tests/                 pytest checks (dynamics, MuJoCo match, physics)
├── docs/                  figures, theory notes, walkthrough
└── results/               raw outputs (gitignored)
```

## Model

The rod (mass m = 1 kg, length L = 1 m, radius r = 0.02 m) hangs on an outer hinge about x (angle q1) and an inner hinge about the rotated y axis (angle q2). From the kinetic and potential energy,

```
T = 1/2 (M11 q1_dot^2 + I_p q2_dot^2),   M11 = I_p cos^2 q2 + I_zz sin^2 q2
U = U0 cos q1 cos q2,                    I_p = m L^2 / 3,  I_zz = m r^2 / 2,  U0 = m g L / 2
```

the Euler-Lagrange equations give

```
M(q) q_ddot + h(q, q_dot) + g(q) = u - b q_dot - c tanh(q_dot / eps)
```

with motor torques u clipped to ±3 N·m. Near upright a small tilt grows like exp(3.836 t), so the rod cannot stand without feedback.

![Control demo](docs/figures/control_demo.png)

## Docs

- [Walkthrough](docs/walkthrough.md)
- [Theory](docs/theory/)
