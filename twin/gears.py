"""How far the gearboxes of the first three joints twist under load.

These joints have an encoder on the motor and another on the arm. Their difference is the twist,
plus a small error of the encoders that repeats with every turn.
"""

from dataclasses import dataclass

import numpy as np

from .friction import Shape


@dataclass
class GearFit:
    joint: int
    softness: float  # deg per Nm at the motor
    play: float  # deg between being pressed to one side and to the other
    explained: float  # share of the twist in the held-out recording

    def as_dict(self):
        return {key: float(value) for key, value in vars(self).items()}


def columns(twin, motion, shape):
    angle = motion.angles[:, twin.joint]
    waves = [wave(turns * angle) for turns in (1, 2) for wave in (np.sin, np.cos)]
    return np.column_stack(
        [
            twin.load(motion),
            motion.pressed(twin.joint, shape.release_deg),
            np.ones(len(angle)),
            *waves,
        ]
    )


def fit(twin, motions, twists, held_out, held_out_twist, shape=None):
    shape = shape or Shape()
    design = np.concatenate([columns(twin, motion, shape) for motion in motions])
    twist = np.concatenate([twist[:, twin.joint] for twist in twists])
    answer = np.linalg.lstsq(design, twist, rcond=None)[0]
    miss = held_out_twist[:, twin.joint] - columns(twin, held_out, shape) @ answer
    explained = 1 - miss.var() / held_out_twist[:, twin.joint].var()
    return GearFit(twin.joint, answer[0], 2 * abs(answer[1]), explained)
