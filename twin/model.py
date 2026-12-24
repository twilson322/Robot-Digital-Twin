"""The twin of each joint: rigid-body torque, friction and, for joint 2, the counterweight."""

from dataclasses import dataclass, field

import numpy as np

from .friction import NAMES, Shape, columns, memory
from .recordings import KEPT_EVERY, smoother
from .robot import LINKS, regressor

RELEASES = np.geomspace(2e-4, 0.2, 25)  # deg
FIRST_MOVE = 0.1  # deg
COUNTERBALANCED = 1  # joint 2 has a gas spring that helps to carry the arm


@dataclass(frozen=True)
class Parts:
    """Which effects a model includes, so that each can be left out to see what it is worth."""

    remembers: bool = True
    warms_up: bool = True
    counterweight: bool = True


@dataclass
class Motion:
    """One recording with its rigid-body torques worked out."""

    angles: np.ndarray
    rates_deg: np.ndarray
    accelerations: np.ndarray
    minutes: np.ndarray
    motor_angles: np.ndarray
    rigid: np.ndarray
    remembered: dict = field(default_factory=dict)

    @classmethod
    def of(cls, recording):
        return cls(
            angles=recording.angles,
            rates_deg=np.rad2deg(recording.rates),
            accelerations=recording.accelerations,
            minutes=recording.clock(),
            motor_angles=recording.motor_angles,
            rigid=regressor(recording.angles, recording.rates, recording.accelerations),
        )

    def every(self, samples):
        """The same motion with fewer moments, for fits that need no friction."""
        kept = slice(None, None, samples)
        return Motion(
            self.angles[kept],
            self.rates_deg[kept],
            self.accelerations[kept],
            self.minutes[kept],
            self.motor_angles,
            self.rigid[kept],
        )

    def pressed(self, joint, release_deg):
        """Friction's memory at the kept samples, read between stored releases."""
        place = np.interp(np.log(release_deg), np.log(RELEASES), np.arange(len(RELEASES)))
        below = min(int(place), len(RELEASES) - 2)
        low, high = (self.stored(joint, index) for index in (below, below + 1))
        return low + (place - below) * (high - low)

    def scored(self, joint, every):
        """Samples to learn from. Which way a joint is pressed is unknown until it first moves."""
        travelled = np.abs(self.motor_angles[::KEPT_EVERY, joint] - self.motor_angles[0, joint])
        first = int(np.argmax(travelled > FIRST_MOVE))
        return slice(first, None, every)

    def stored(self, joint, index):
        if (joint, index) not in self.remembered:
            full = memory(self.motor_angles[:, joint], RELEASES[index])
            # Smoothed like the measured torque it is compared with.
            self.remembered[joint, index] = smoother(3)(full)[::KEPT_EVERY]
        return self.remembered[joint, index]


def base_columns(rigid, tolerance=1e-7):
    """Combinations of mass parameters that can be told apart from torque, as a matrix that turns
    all sixty columns into independent ones."""
    scale = np.linalg.norm(rigid, axis=0)
    used = scale > 1e-9 * scale.max()
    _, values, rows = np.linalg.svd(rigid[:, used] / scale[used], full_matrices=False)
    kept = values > tolerance * values[0]
    out = np.zeros((rigid.shape[1], kept.sum()))
    out[used] = (rows[kept] / values[kept, None]).T / scale[used, None] * np.sqrt(len(rigid))
    return out


class JointTwin:
    """Torque of one motor, linear in its coefficients once the friction shape is chosen."""

    def __init__(self, joint, motions, parts=None):
        self.joint = joint
        self.parts = parts or Parts()
        self.load_weights = None
        self.base = base_columns(np.concatenate([self.inertial(motion)[::5] for motion in motions]))

    @classmethod
    def restored(cls, joint, base, load_weights):
        """A twin that has already been fitted, from its saved numbers."""
        twin = cls.__new__(cls)
        twin.joint, twin.parts, twin.base, twin.load_weights = joint, Parts(), base, load_weights
        return twin

    def inertial(self, motion):
        """Rigid-body columns with the motor's own inertia as the last one."""
        return np.column_stack([motion.rigid[:, self.joint], motion.accelerations[:, self.joint]])

    def learn_load(self, motions, torques):
        """Friction grows with the load, and the load is not known before the first fit. So a first
        fit without that effect estimates it."""
        size = self.base.shape[1]
        self.load_weights = np.zeros(size)
        design = np.concatenate([self.matrix(motion, Shape()) for motion in motions])
        torque = np.concatenate([torque[:, self.joint] for torque in torques])
        self.load_weights = np.linalg.lstsq(design, torque, rcond=None)[0][:size]

    def load(self, motion):
        return self.inertial(motion) @ self.base @ self.load_weights

    def names(self):
        rigid = [f"mass combination {n + 1}" for n in range(self.base.shape[1])]
        friction = [name for name in NAMES if self.parts.warms_up or "cold" not in name]
        return [*rigid, *friction, *(["spring 1", "spring 2"] if self.has_spring() else [])]

    def has_spring(self):
        return self.joint == COUNTERBALANCED and self.parts.counterweight

    def matrix(self, motion, shape, samples=slice(None)):
        rate = motion.rates_deg[samples, self.joint]
        if self.parts.remembers:
            pressed = motion.pressed(self.joint, shape.release_deg)[samples]
        else:
            pressed = np.tanh(rate / 0.5)
        friction = columns(
            rate, pressed, self.load(motion)[samples], motion.minutes[samples], shape
        )
        if not self.parts.warms_up:
            friction = friction[:, :-1]
        blocks = [self.inertial(motion)[samples] @ self.base, friction]
        if self.has_spring():
            # Its pull along the plain sine and cosine cannot be told apart from the arm's weight.
            angle = 2 * motion.angles[samples, self.joint]
            blocks.append(np.column_stack([np.sin(angle), np.cos(angle)]))
        return np.hstack(blocks)


def all_twins(motions, torques, parts=None):
    twins = [JointTwin(joint, motions, parts) for joint in range(LINKS)]
    for twin in twins:
        twin.learn_load(motions, torques)
    return twins


__all__ = ["JointTwin", "Motion", "Parts", "Shape", "all_twins", "base_columns"]
