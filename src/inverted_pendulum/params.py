"""Physical parameters of the gimbal inverted pendulum.

Every number in the repo comes from here. The rod is a uniform solid cylinder,
pinned at its base by two perpendicular hinges (a 2-axis gimbal):
  - outer hinge: about the fixed x axis, angle q1 (rad)
  - inner hinge: about the y axis carried by the outer ring, angle q2 (rad)

Base values are chosen. Inertias, the energy scale and the growth rate are
computed from them, so changing one base value updates everything.
"""
from dataclasses import dataclass
import math

TIME_STEP = 0.001  # s, simulation step for both the hand model and MuJoCo


@dataclass(frozen=True)
class PendulumParams:
    # rod
    mass: float = 1.0  # kg
    length: float = 1.0  # m, pivot to tip
    radius: float = 0.02  # m
    gravity: float = 9.81  # m/s^2

    # joint losses (same on both hinges)
    viscous_damping: float = 0.0  # N*m*s/rad, b in tau = -b * q_dot
    coulomb_friction: float = 0.0  # N*m, c in tau = -c * tanh(q_dot / eps)
    friction_smoothing_width: float = 1e-3  # rad/s, eps in coulomb_friction

    # motors (one per hinge)
    motor_torque_limit: float = 3.0  # N*m, command is clipped to +-limit
    motor_gear: float = 1.0  # 1, output torque = gear * clipped command

    # ---- computed from the values above ----

    @property
    def center_inertia(self) -> float:
        """Moment of inertia about the center of mass, axis across the rod (kg*m^2).
        Solid cylinder: integral of (y^2 + z^2) dm = m r^2 / 4 (disk part) + m L^2 / 12 (length part)
                      = m (3 r^2 + L^2) / 12.
        The thin-rod formula m L^2 / 12 is the r -> 0 limit."""
        return self.mass * (3.0 * self.radius**2 + self.length**2) / 12.0

    @property
    def pivot_inertia(self) -> float:
        """Moment of inertia about the pivot, axis across the rod (parallel-axis theorem):
        I_center + m (L/2)^2 = m r^2 / 4 + m L^2 / 3 (kg*m^2)."""
        return self.center_inertia + self.mass * (self.length / 2.0) ** 2

    @property
    def axial_inertia(self) -> float:
        """Moment of inertia about the rod's own long axis (the zz entry of the
        body inertia tensor), solid cylinder: m r^2 / 2 (kg*m^2)."""
        return self.mass * self.radius**2 / 2.0

    @property
    def gravity_energy_scale(self) -> float:
        """U0 = m g L / 2 (J): potential energy of the upright rod above the pivot."""
        return self.mass * self.gravity * self.length / 2.0

    @property
    def unstable_growth_rate(self) -> float:
        """Small-tilt growth rate near upright, sqrt(U0 / I_pivot) (1/s).
        From I_pivot * theta_ddot = U0 * theta, so theta grows like exp(rate * t)."""
        return math.sqrt(self.gravity_energy_scale / self.pivot_inertia)


FRICTIONLESS = PendulumParams()
DAMPED = PendulumParams(viscous_damping=0.04)
DAMPED_WITH_FRICTION = PendulumParams(viscous_damping=0.04, coulomb_friction=0.02)
