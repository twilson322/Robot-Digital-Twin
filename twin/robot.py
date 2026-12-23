"""Rigid-body dynamics of a six-axis arm, written so that joint torque is linear in the mass
parameters of its links.

Every link has ten parameters: its mass, three mass moments (mass times center of mass) and six
inertias about the joint. Arrays hold one row per moment in time.
"""

from dataclasses import dataclass

import numpy as np

LINKS = 6
PER_LINK = 10
GRAVITY = 9.81


@dataclass(frozen=True)
class Geometry:
    """KUKA KR300 R2500 ultra, from its data sheet, in meters."""

    shoulder_out: float = 0.350
    shoulder_up: float = 0.675
    upper_arm: float = 1.150
    elbow_up: float = -0.041
    forearm: float = 1.000
    # The recordings count from the pose the robot rests in, with the upper arm straight up.
    rest_deg: tuple = (0.0, -90.0, 90.0, 0.0, 0.0, 0.0)

    def joint_axes(self):
        """Turning axis of each joint in its own link's frame, with every frame parallel to the
        world when all angles are zero. KUKA counts most joints the other way around."""
        return np.array(
            [[0, 0, -1], [0, 1, 0], [0, 1, 0], [-1, 0, 0], [0, 1, 0], [-1, 0, 0]], dtype=float
        )

    def joint_offsets(self):
        """Where each joint sits, seen from the one before it."""
        return np.array(
            [
                [0, 0, self.shoulder_up],
                [self.shoulder_out, 0, 0],
                [self.upper_arm, 0, 0],
                [0, 0, -self.elbow_up],
                [self.forearm, 0, 0],
                [0, 0, 0],
            ]
        )


def rotations(axis, angle):
    """Rotation matrices about one axis, one for each angle."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    sine, cosine = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + sine * cross + (1 - cosine) * (cross @ cross)


def turn(matrices, vectors):
    return np.einsum("nij,nj->ni", matrices, vectors)


def turn_back(matrices, vectors):
    return np.einsum("nji,nj->ni", matrices, vectors)


def link_motion(angles, rates, accelerations, geometry):
    """Rotation to the link before it, angular velocity, angular acceleration and acceleration of
    the joint (with gravity as an upward acceleration), for every link in its own frame."""
    count = len(angles)
    spin = np.zeros((count, 3))
    spin_rate = np.zeros((count, 3))
    push = np.tile([0.0, 0.0, GRAVITY], (count, 1))
    rest = np.deg2rad(geometry.rest_deg)
    motion = []
    for link, (axis, offset) in enumerate(
        zip(geometry.joint_axes(), geometry.joint_offsets(), strict=True)
    ):
        push = push + np.cross(spin_rate, offset) + np.cross(spin, np.cross(spin, offset))
        rotation = rotations(axis, angles[:, link] + rest[link])
        push = turn_back(rotation, push)
        carried = turn_back(rotation, spin)
        turning = rates[:, link, None] * axis
        spin_rate = (
            turn_back(rotation, spin_rate)
            + accelerations[:, link, None] * axis
            + np.cross(carried, turning)
        )
        spin = carried + turning
        motion.append((rotation, spin, spin_rate, push))
    return motion


def unit_load(parameter, spin, spin_rate, push):
    """Force and torque at the joint that one unit of a link's mass parameter asks for."""
    if parameter == 0:
        return push, np.zeros_like(push)
    if parameter <= 3:
        lever = np.zeros(3)
        lever[parameter - 1] = 1
        force = np.cross(spin_rate, lever) + np.cross(spin, np.cross(spin, lever))
        return force, np.cross(lever, push)
    rows, columns = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))[parameter - 4]
    inertia = np.zeros((3, 3))
    inertia[rows, columns] = inertia[columns, rows] = 1
    return np.zeros_like(push), spin_rate @ inertia + np.cross(spin, spin @ inertia)


def regressor(angles, rates, accelerations, geometry=None):
    """Joint torque per unit of every mass parameter, shaped (moments, joints, parameters)."""
    geometry = geometry or Geometry()
    motion = link_motion(angles, rates, accelerations, geometry)
    axes, offsets = geometry.joint_axes(), geometry.joint_offsets()
    out = np.zeros((len(angles), LINKS, LINKS * PER_LINK))
    for link in range(LINKS):
        for parameter in range(PER_LINK):
            force, torque = unit_load(parameter, *motion[link][1:])
            for joint in range(link, -1, -1):
                out[:, joint, link * PER_LINK + parameter] = torque @ axes[joint]
                rotation = motion[joint][0]
                force = turn(rotation, force)
                torque = turn(rotation, torque) + np.cross(offsets[joint], force)
    return out
