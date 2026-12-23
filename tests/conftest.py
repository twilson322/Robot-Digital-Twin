import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twin.model import Motion  # noqa: E402
from twin.recordings import KEPT_EVERY, SAMPLE_TIME, Recording  # noqa: E402
from twin.robot import LINKS  # noqa: E402


def swing(seconds, seed):
    """Smooth random joint angles in rad with their exact speeds and accelerations."""
    random = np.random.default_rng(seed)
    time = np.arange(0, seconds, SAMPLE_TIME)
    angles, rates, accelerations = np.zeros((3, len(time), LINKS))
    for joint in range(LINKS):
        for turning in random.uniform(0.3, 1.8, 4):  # rad/s
            size, phase = random.uniform(0.1, 0.3), random.uniform(0, 2 * np.pi)
            angles[:, joint] += size * np.sin(turning * time + phase)
            rates[:, joint] += size * turning * np.cos(turning * time + phase)
            accelerations[:, joint] -= size * turning**2 * np.sin(turning * time + phase)
    return time, angles, rates, accelerations


@pytest.fixture
def make_motion():
    def make(seconds=120, seed=1, minutes=0):
        _, angles, rates, accelerations = swing(seconds, seed)
        kept = slice(None, None, KEPT_EVERY)
        return Motion.of(
            Recording(
                minutes=minutes,
                angles=angles[kept],
                rates=rates[kept],
                accelerations=accelerations[kept],
                torques=np.zeros((len(angles[kept]), LINKS)),
                motor_angles=np.rad2deg(angles),
                twist=np.zeros((len(angles[kept]), 3)),
            )
        )

    return make
