# CLAUDE.md

Rules for Claude Code sessions in this repository.

## Purpose

Portfolio repo for robotics simulation and modeling internships. The system is a rigid rod balanced upright on a two-hinge gimbal (two perpendicular hinges, 2 DOF), so it can fall in any direction. The repo covers hand-derived Euler-Lagrange equations of motion, RK4 simulation, verification against MuJoCo, PD and computed-torque control, and analyses of stability, accuracy and identifiability.

## Who writes what

- The owner writes ALL physics, math, dynamics, control and analysis code himself.
- Claude may review code, explain, find bugs, suggest tests, and write boilerplate (CI, config, plotting helpers) only when asked.
- Claude must not write model or analysis code unless explicitly asked for that specific file.

## Layout rules

- Reusable code goes in `src/inverted_pendulum/`.
- One result per script in `scripts/`.
- One analysis per script in `analyses/`.
- Curated README figures go in `docs/figures/` (committed).
- Raw outputs go in `results/` (gitignored).

## Code style

- Every physical quantity has its units in a comment.
- numpy and matplotlib imports end with `# type: ignore`.
- Each script has a comment block per STEP with "What we have / What we want / Why", plus the formulas.

## Figures

- Save to the repo's `results/` folder with a timestamp in every file name:
  `TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")`
- Print `saved the figure` after saving.
- Call `plt.show()` at the end.

## Honesty

Never claim "verified" or add a number to the README unless the code was run.

## Writing

No em dashes anywhere: files, comments, commit messages.

## Git

- Commit messages start with `feat:`, `fix:`, `test:`, `docs:` or `chore:`.
- After the first commit, work on a branch and open a pull request. Never commit directly to main.
