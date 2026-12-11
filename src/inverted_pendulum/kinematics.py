"""Kinematics: where the rod points for given hinge angles.

The body frame is the world frame rotated first about x by q1 (outer hinge),
then about the new y axis by q2 (inner hinge):

    R(q) = R_x(q1) R_y(q2)

The rod lies along the body z axis, so its unit direction is the third column of R:

    u(q) = R(q) e_z = (sin q2, -sin q1 cos q2, cos q1 cos q2)
"""
import numpy as np  # type: ignore

from .params import PendulumParams


def rod_axis(angles: np.ndarray) -> np.ndarray:
    """Unit vector along the rod (1) for angles (q1, q2) in rad."""
    q1, q2 = angles
    return np.array([np.sin(q2), -np.sin(q1) * np.cos(q2), np.cos(q1) * np.cos(q2)])


def tip_position(angles: np.ndarray, params: PendulumParams) -> np.ndarray:
    """Tip position (m) in the world frame, pivot at the origin."""
    return params.length * rod_axis(angles)


def start_angles_from_tilt(tilt: float, lean_direction: float) -> np.ndarray:
    """Hinge angles (q1, q2) in rad that tilt the rod by `tilt` (rad) from upright
    toward the horizontal direction `lean_direction` (rad, measured from +x toward +y).

    Solve u(q) = (sin t cos d, sin t sin d, cos t):
        q2 = arcsin(sin t cos d)
        q1 = arcsin(-sin t sin d / cos q2)
    Valid for tilt < 90 deg (the rod above the pivot).
    """
    q2 = np.arcsin(np.sin(tilt) * np.cos(lean_direction))
    q1 = np.arcsin(-np.sin(tilt) * np.sin(lean_direction) / np.cos(q2))
    return np.array([q1, q2])


def tilt_angle(angles: np.ndarray) -> np.ndarray:
    """Tilt from upright (rad): the angle between the rod and the vertical.

    cos(tilt) = u_z = cos q1 cos q2. Works on one pair (q1, q2) or on an (N, 2) array.
    """
    angles = np.asarray(angles)
    return np.arccos(np.cos(angles[..., 0]) * np.cos(angles[..., 1]))
