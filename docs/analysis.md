# Analysis: predictions, each checked in simulation

Every section ends with a number. `check_predictions.py`, `recovery_limit.py` and `controller_analysis.py` in `scripts/` print the simulated value next to it.

| Symbol | Meaning | Value |
|---|---|---|
| $m, L, r$ | rod mass, length, radius | 1 kg, 1 m, 0.02 m |
| $q_1, q_2$ | outer and inner hinge angles, 0 is upright | rad |
| $I_p$ | moment of inertia about the pivot, axis across the rod | 0.33343 kg·m² |
| $I_{zz}$ | moment of inertia about the rod's longitudinal axis | 2.0e-4 kg·m² |
| $U_0 = mgL/2$ | gravity energy scale | 4.905 J |
| $b$ | viscous damping per hinge | 0.04 N·m·s/rad |
| $u$ | motor torque, limited to $u_{max}$ | 3 N·m |

## 1. Where do the equations of motion come from?

**Inertias.** For a solid cylinder, about the center of mass and then moved to the pivot with the parallel axis theorem:

$$I_p = \frac{m}{12}(3r^2 + L^2) + m\left(\frac{L}{2}\right)^2, \qquad I_{zz} = \frac{1}{2} m r^2$$

**Orientation.** The outer hinge turns about the fixed $x$ axis, the inner hinge about the $y$ axis it carries, so $R = R_x(q_1) R_y(q_2)$.

**Angular velocity.** Written in the rod's own axes, the outer hinge rate splits between "across the rod" and "along the rod":

$$\omega = (\dot q_1 \cos q_2, \ \dot q_2, \ \dot q_1 \sin q_2)$$

**Energies.** The pivot is fixed, so all kinetic energy is rotation about it:

$$T = \tfrac{1}{2}\left(M_{11}\thinspace \dot q_1^2 + I_p\thinspace \dot q_2^2\right), \qquad M_{11} = I_p \cos^2 q_2 + I_{zz} \sin^2 q_2$$

$$U = U_0 \cos q_1 \cos q_2$$

**Euler-Lagrange.** Apply $\frac{d}{dt}\frac{\partial T}{\partial \dot q_i} - \frac{\partial T}{\partial q_i} + \frac{\partial U}{\partial q_i} = \tau_i$. Because $M_{11}$ depends on $q_2$, its derivative $\partial M_{11}/\partial q_2 = (I_{zz} - I_p)\sin 2q_2$ creates the velocity terms:

$$M_{11}\ddot q_1 + (I_{zz} - I_p)\sin(2q_2)\thinspace \dot q_1 \dot q_2 - U_0 \sin q_1 \cos q_2 = \tau_1$$

$$I_p\ddot q_2 - \tfrac{1}{2}(I_{zz} - I_p)\sin(2q_2)\thinspace \dot q_1^2 - U_0 \cos q_1 \sin q_2 = \tau_2$$

The torque is $\tau = u - b\dot q - c\tanh(\dot q/\varepsilon)$. The $\tanh$ replaces the jump in Coulomb friction so that RK4 sees a smooth function.

**Check.** The mass matrix, the velocity and gravity torques, and full trajectories are compared with MuJoCo in `tests/`.

## 2. Why does the rod fall?

Near upright, $\sin q \approx q$ and the velocity terms are second order, so each hinge obeys

$$I_p \ddot q = U_0\thinspace q$$

Try $q = e^{st}$: $s = \pm\Omega$ with

$$\Omega = \sqrt{U_0 / I_p} = 3.835 \text{ 1/s}$$

One root is positive, so upright is unstable. From rest, $q(t) = q_0 \cosh \Omega t$: a small tilt grows about tenfold in 0.78 s.

**Check.** Growth rate from the nonlinear simulation: 3.8354 1/s.

## 3. Why does PD stop at 28.8 deg instead of 15 deg?

With $u = -k_p(q - q^\ast) - k_d \dot q$ and the rod at rest, only two torques are left, and they must cancel:

$$k_p (q - q^\ast) = U_0 \sin q$$

PD produces torque only when there is an error, and gravity needs torque, so an error must remain. With $k_p = 9.81$ N·m/rad and $q^\ast = 15$ deg the solution is $q = 28.80$ deg.

Two ways to remove it:

- **Gravity compensation** adds $g(q)$ from the model, so PD has nothing left to fight. It is only as good as the model: if the real rod is 10% heavier, the rod settles 0.78 deg past the target.
- **Integral action** learns the holding torque from the error itself and needs no model.

**Check.** Simulated PD angle: 28.80 deg. Simulated error with 10% extra mass: 0.78 deg.

## 4. How much integral gain is too much?

Add $-k_i \int (q - q^\ast)\thinspace dt$ and linearize at the target, with $k = k_p - U_0 \cos q^\ast$ (the net stiffness: motor minus gravity):

$$I_p s^3 + (k_d + b) s^2 + k\thinspace s + k_i = 0$$

The Routh-Hurwitz condition for a cubic says all roots are stable when all coefficients are positive and the product of the middle two exceeds the product of the outer two:

$$0 < k_i < \frac{(k_d + b)\thinspace k}{I_p} = 38.9 \text{ N·m/(rad·s)}$$

It also explains why PI fails: with $k_d = 0$ only the small joint damping is left, and the limit drops to 0.61.

**Check.** Starting 0.1 deg from the target, the error shrinks at 95% of the limit and grows at 105%.

**This limit is local.** Starting from upright, the rod falls even at 80% of it, because the swing saturates the motor. The comparison figure uses $k_i = 10$.

## 5. What does the motor limit allow?

The formulas above ignore the 3 N·m limit. On one hinge, the best any controller can do is push at full torque. That balances gravity at

$$q_c = \arcsin(u_{max}/U_0) = 37.7 \text{ deg}$$

Beyond $q_c$ gravity wins from rest, whatever the controller. For a rod that is already moving, constant torque conserves $\tfrac{1}{2} I_p \dot q^2 + U_0\cos q + u_{max}\thinspace q$, which gives the whole boundary between "recovers" and "falls".

**Check.** PD and LQR both reach this boundary to within 0.1 deg in simulation. LQR recovers faster (1.05 s against 1.46 s from 30 deg), but not from further. To recover from larger tilts, change the motor, not the controller.

## 6. From P to MPC: what each controller adds

All of them see the same error $e = q - q^\ast$ on the same rod. Linearized at the target, with net stiffness $k = k_p - U_0\cos q^\ast$, each closed loop shows what is missing.

| Controller | Torque $u$ | Closed loop | What goes wrong |
|---|---|---|---|
| P | $-k_p e$ | $I_p s^2 + b s + k$ | almost no damping: it swings to about twice the settling angle |
| PI | $-k_p e - k_i\int e$ | $I_p s^3 + b s^2 + k s + k_i$ | unstable for $k_i > 0.61$ (section 4) |
| PD | $-k_p e - k_d\dot q$ | $I_p s^2 + (k_d + b) s + k$ | stable, but no holding torque without an error (section 3) |
| PD + gravity | $g(q) - k_p e - k_d\dot q$ | $I_p s^2 + (k_d + b) s + k_p$ | only as accurate as the model |
| PID | $-k_p e - k_i\int e - k_d\dot q$ | section 4 | needs time to learn the holding torque |
| PID + gravity | $g(q) - k_p e - k_i\int e - k_d\dot q$ | $I_p s^3 + (k_d + b) s^2 + k_p s + k_i$ | still overshoots a little |

**PID overshoots by design here.** Its integral starts at zero, so at first it behaves like PD and heads for 28.8 deg. Only then does the integral pull it back to 15. That detour is why it falls for targets above 17 deg, and for a 10% heavier rod.

**How much must it overshoot?** At rest on the target, $e = 0$ and $\dot q = 0$, so the integral alone holds the rod:

$$k_i \int_0^\infty e\thinspace dt = U_0 \sin q^\ast \quad\Rightarrow\quad \int_0^\infty e\thinspace dt = \frac{U_0 \sin q^\ast}{k_i} = 7.27 \text{ deg·s}$$

The area above the target must beat the area below it by this amount. No choice of $k_p$ or $k_d$ changes that.

**Gravity compensation removes the reason.** Now $g(q)$ holds the rod, so the integral has to end at zero. The rod starts below the target, so it must still pass it for a while, but the two areas only need to cancel. The overshoot falls from 14.4 to 4.2 deg. If the real rod is 10% heavier, the integral supplies just the missing 10%.

This assumes that the anti-windup rule never freezes the integral. That holds here, because the torque stays below 3 N·m for the whole move to 15 deg.

**Check.** Net area in simulation: 7.29 deg·s for PID, 0.01 for PID + gravity.

**LQR** chooses the gains instead of guessing them. With $x = (q - q^\ast, \dot q)$ and $v = u - u_{eq}$, it minimizes

$$J = \int \left(x^\top Q x + v^\top R v\right) dt$$

and the answer is $v = -Kx$. Nothing in $J$ mentions the 3 N·m limit. The torque is simply cut off afterwards.

**MPC** minimizes the same cost over the next 0.8 s, with the limit as a constraint:

$$\min_{v_0, \dots, v_{N-1}} \ \sum_{j=1}^{N-1} x_j^\top Q x_j + x_N^\top P x_N + \sum_{j=0}^{N-1} v_j^\top R v_j \quad \text{subject to} \quad |u_{eq} + v_j| \le 3$$

It applies the first command, waits 20 ms and plans again. Stacking the states turns this into a quadratic program, solved with OSQP. The final cost $P$ comes from the discrete Riccati equation, so when the limit is not active, MPC and LQR give the same command.

**Check.** `tests/test_mpc.py` confirms that equality, and compares one saturated plan with an independent SciPy solver.

## 7. Why does LQR fall at 35 deg when MPC does not?

Holding 35 deg takes $U_0 \sin 35° = 2.81$ N·m. The motor has 3, so only 0.19 N·m is left for braking. Arrive too fast and the rod passes $q_c = 37.7$ deg, where gravity wins.

LQR's gains assume any torque is available, so it starts braking slightly too late. It reaches 35 deg still moving at 0.61 rad/s, which is $\tfrac12 I_p\dot q^2 = 0.062$ J. Between 35 and 37.7 deg, full torque can absorb only

$$U_0(\cos q_c - \cos 35°) + 3\thinspace (q_c - 35°) = 0.0044 \text{ J}$$

so the fall is certain by then. MPC sees in advance that braking will be weak. It brakes a little earlier and arrives at 35 deg with almost no speed.

**Check.** With the default tuning, LQR holds targets up to 33 deg and MPC up to 37.

**A fair objection** is that LQR could be tuned to move more slowly. It can: with a slower tuning it also reaches 37 deg, but it then needs 1.98 s to settle at 15 deg instead of 0.76 s. For LQR, speed and safety are one trade-off. MPC separates them: its fastest tuning settles in 0.34 s and still reaches 37 deg.

**This does not contradict section 5.** Recovering from a tilt needs full torque in one direction, and every reasonable controller applies it. Moving to a steep target needs braking at the right moment, and that takes planning.
