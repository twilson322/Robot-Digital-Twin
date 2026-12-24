"""The six motors of the arm. Each one is a spinning mass that drives its joint through a gearbox
that gives a little, with the friction that the twin learned.
"""

from dataclasses import dataclass

import numpy as np

from twin.friction import RATE_SCALE

COUNTERBALANCED = 1
GEAR_DAMPING = 0.1  # share of critical, against ringing between motor and arm
SUBSTEPS = 4


@dataclass
class Friction:
    """One draw from the calibration for all six motors, stepped through time."""

    release: np.ndarray  # deg
    sticking_rate: np.ndarray  # deg/s
    warmup: np.ndarray  # minutes
    coefficients: np.ndarray  # motors by terms, in the order of twin.friction.NAMES
    spring: np.ndarray  # Nm, the parts of the counterweight at twice the angle of joint 2
    minutes: float

    def __post_init__(self):
        self.pressed = np.zeros(len(self.release))

    def torque(self, rate, travelled, load, angle):
        """`travelled` is the joint angle since the last call, in deg."""
        keep = np.exp(-np.abs(travelled) / self.release)
        way = np.sign(travelled)
        self.pressed = way + (self.pressed - way) * keep
        speed, share = np.abs(rate), rate / RATE_SCALE
        offset, dry, loaded, sticking, viscous, easing, cold = self.coefficients.T
        out = (
            offset
            + self.pressed
            * (dry + loaded * np.abs(load) + sticking * np.exp(-speed / self.sticking_rate))
            + viscous * share
            + easing * share * speed / RATE_SCALE
            + cold * share * np.exp(-self.minutes / self.warmup)
        )
        double = 2 * angle[COUNTERBALANCED]
        out[COUNTERBALANCED] += self.spring @ [np.sin(double), np.cos(double)]
        return out


class Motors:
    def __init__(self, arm, friction, angle, step):
        self.ratio, self.rotor = np.array(arm["ratios"]), np.array(arm["rotors"])
        self.stiffness = np.array(arm["stiffness"])
        self.damping = 2 * GEAR_DAMPING * np.sqrt(self.stiffness * self.rotor)
        self.counterweight = np.array(arm["counterweight"])
        self.friction, self.step = friction, step / SUBSTEPS
        self.angle, self.rate = angle.copy(), np.zeros(len(angle))

    def drive(self, torque, unknown, joint_angle, joint_rate):
        """Turns the motors for one step of the arm and returns the torque on every joint.
        `unknown` is the part of the motor torque that the twin cannot explain."""
        total = np.zeros(len(torque))
        for _ in range(SUBSTEPS):
            twist = self.stiffness * (self.angle - joint_angle)
            gear = twist + self.damping * (self.rate - joint_rate)
            travelled = np.rad2deg(self.rate * self.step)
            drag = self.friction.torque(
                np.rad2deg(self.rate), travelled, gear / self.ratio, joint_angle
            )
            self.rate = self.rate + self.step / self.rotor * (
                self.ratio * (torque - drag - unknown) - gear
            )
            self.angle = self.angle + self.step * self.rate
            total += gear / SUBSTEPS
        lean = joint_angle[COUNTERBALANCED]
        total[COUNTERBALANCED] -= self.counterweight @ [np.sin(lean), np.cos(lean)]
        return total
