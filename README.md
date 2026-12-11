# Inverted Pendulum: Hand-Derived 2-DOF Model Verified Against MuJoCo

![tests](https://github.com/57baek/inverted-pendulum-model/actions/workflows/tests.yml/badge.svg)

A rigid rod balanced upright on a two-hinge gimbal (two perpendicular hinges), so it can fall in any direction. The equations of motion are derived by hand with Euler-Lagrange, simulated with RK4, and verified against MuJoCo. The system is controlled with PD and computed-torque control, and analyzed for stability, accuracy and identifiability.

> Work in progress: sections are filled in as each result is verified.

## Results at a glance

| Check | Result | Tolerance |
|-------|--------|-----------|

## Concepts demonstrated

| Concept | Where | Evidence |
|---------|-------|----------|

## Quickstart

```bash
mamba env create -f environment.yml
conda activate inverted-pendulum
pip install -e . && pytest
```

## Repository map

```
inverted-pendulum-model/
├── README.md
├── LICENSE
├── CLAUDE.md
├── environment.yml
├── pyproject.toml
├── .gitignore
├── .github/workflows/tests.yml
├── src/inverted_pendulum/__init__.py
├── scripts/
├── analyses/
├── tests/test_import.py
├── docs/figures/
├── docs/theory/
├── docs/walkthrough.md
└── results/
```

## Model

Coming soon.

## Docs

- [Walkthrough](docs/walkthrough.md)
- [Theory](docs/theory/)
