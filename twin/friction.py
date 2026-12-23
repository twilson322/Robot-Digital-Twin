"""Friction that remembers which way a joint last turned.

A joint that stops does not lose its friction. It stays pressed against one side until it has moved
back a few thousandths of a degree (Dahl, 1968).
"""

from dataclasses import astuple, dataclass

import numpy as np

RATE_SCALE = 50  # deg/s


@dataclass(frozen=True)
class Shape:
    """The parts of the friction curve that torque does not depend on linearly."""

    release_deg: float = 0.003  # travel after which the memory has faded to a third
    sticking_rate: float = 2.0  # deg/s below which extra friction appears
    warmup_minutes: float = 50.0

    def as_array(self):
        return np.array(astuple(self))


def memory(motor_angle, release_deg):
    """From -1 to 1: which side the joint is pressed against, for every angle in the series."""
    steps = np.diff(motor_angle, prepend=motor_angle[0])
    fade = np.exp(-np.abs(steps) / release_deg)
    side = np.sign(steps)
    out = np.empty(len(steps))
    pressed = 0.0
    for index, (kept, way) in enumerate(zip(fade.tolist(), side.tolist(), strict=True)):
        pressed = way + (pressed - way) * kept if way else pressed
        out[index] = pressed
    return out


NAMES = (
    "offset",
    "dry",
    "dry, per load",
    "sticking",
    "viscous, warm",
    "viscous, easing at speed",
    "viscous, extra when cold",
)


def columns(rate_deg, pressed, load, minutes, shape):
    """Torque per unit of each friction coefficient, in the order of NAMES. `load` is the torque the
    gearbox carries, in Nm at the motor."""
    speed = np.abs(rate_deg)
    return np.column_stack(
        [
            np.ones_like(speed),
            pressed,
            pressed * np.abs(load),
            pressed * np.exp(-speed / shape.sticking_rate),
            rate_deg / RATE_SCALE,
            rate_deg * speed / RATE_SCALE**2,
            rate_deg / RATE_SCALE * np.exp(-minutes / shape.warmup_minutes),
        ]
    )
