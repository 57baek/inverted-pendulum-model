# Analysis: four predictions, each checked in simulation

Every section ends with a number. `python scripts/check_predictions.py` and `python scripts/recovery_limit.py` print the simulated value next to it.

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

$$T = \tfrac{1}{2}\left(M_{11}\,\dot q_1^2 + I_p\,\dot q_2^2\right), \qquad M_{11} = I_p \cos^2 q_2 + I_{zz} \sin^2 q_2$$

$$U = U_0 \cos q_1 \cos q_2$$

**Euler-Lagrange.** Apply $\frac{d}{dt}\frac{\partial T}{\partial \dot q_i} - \frac{\partial T}{\partial q_i} + \frac{\partial U}{\partial q_i} = \tau_i$. Because $M_{11}$ depends on $q_2$, its derivative $\partial M_{11}/\partial q_2 = (I_{zz} - I_p)\sin 2q_2$ creates the velocity terms:

$$M_{11}\ddot q_1 + (I_{zz} - I_p)\sin(2q_2)\,\dot q_1 \dot q_2 - U_0 \sin q_1 \cos q_2 = \tau_1$$

$$I_p\ddot q_2 - \tfrac{1}{2}(I_{zz} - I_p)\sin(2q_2)\,\dot q_1^2 - U_0 \cos q_1 \sin q_2 = \tau_2$$

The torque is $\tau = u - b\dot q - c\tanh(\dot q/\varepsilon)$. The $\tanh$ replaces the jump in Coulomb friction so that RK4 sees a smooth function.

**Check.** The mass matrix, the velocity and gravity torques, and full trajectories are compared with MuJoCo in `tests/`.

## 2. Why does the rod fall?

Near upright, $\sin q \approx q$ and the velocity terms are second order, so each hinge obeys

$$I_p \ddot q = U_0\, q$$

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

Add $-k_i \int (q - q^\ast)\,dt$ and linearize at the target, with $k = k_p - U_0 \cos q^\ast$ (the net stiffness: motor minus gravity):

$$I_p s^3 + (k_d + b) s^2 + k\, s + k_i = 0$$

The Routh-Hurwitz condition for a cubic says all roots are stable when all coefficients are positive and the product of the middle two exceeds the product of the outer two:

$$0 < k_i < \frac{(k_d + b)\,k}{I_p} = 38.9 \text{ N·m/(rad·s)}$$

It also explains why PI fails: with $k_d = 0$ only the small joint damping is left, and the limit drops to 0.61.

**Check.** Starting 0.1 deg from the target, the error shrinks at 95% of the limit and grows at 105%.

**This limit is local.** Starting from upright, the rod falls even at 80% of it, because the swing saturates the motor. The comparison figure uses $k_i = 10$.

## 5. What does the motor limit allow?

The formulas above ignore the 3 N·m limit. On one hinge, the best any controller can do is push at full torque. That balances gravity at

$$q_c = \arcsin(u_{max}/U_0) = 37.7 \text{ deg}$$

Beyond $q_c$ gravity wins from rest, whatever the controller. For a rod that is already moving, constant torque conserves $\tfrac{1}{2} I_p \dot q^2 + U_0\cos q + u_{max}\, q$, which gives the whole boundary between "recovers" and "falls".

**Check.** PD and LQR both reach this boundary to within 0.1 deg in simulation. LQR recovers faster (1.05 s against 1.46 s from 30 deg), but not from further. To recover from larger tilts, change the motor, not the controller.
