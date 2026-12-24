"""Tries out robot motions on the calibrated twin before a robot would do them.

The task is to swing the stretched arm from one side to the other. No motor may need more torque or
turn faster than it did in the recordings, because the twin was never tested beyond that.
"""

from dataclasses import astuple, dataclass

import numpy as np

from .calibrate import Calibration, unpack
from .model import JointTwin, Motion
from .recordings import KEPT_EVERY, SAMPLE_TIME, Recording
from .robot import LINKS

SWING_DEG = 60  # joint 1 goes from one side to the other by twice this
STRETCHED = np.array([0, 35, -60, 0, 0, 0], dtype=float)  # deg from the rest pose
FOLDED = np.array([0, -20, 20, 0, 0, 0], dtype=float)
SETTLE = 1.0  # s of standing still at each end
ROUNDS = 3  # there and back again, of which the middle one counts


@dataclass(frozen=True)
class Swing:
    seconds: float
    fold: float  # 0 stays stretched, 1 folds the arm fully halfway
    ramp: float  # share of the time spent on speeding up, and again on slowing down

    def __iter__(self):
        return iter(astuple(self))


def ease(share):
    """Rises from 0 to 1 with no jump in acceleration, with its first two derivatives."""
    share = np.clip(share, 0, 1)
    return (
        share**3 * (10 - 15 * share + 6 * share**2),
        30 * share**2 * (1 - share) ** 2,
        60 * share * (1 - share) * (1 - 2 * share),
    )


def travel(share, ramp):
    """Share of the way covered, with its derivatives, when speeding up and slowing down each take
    `ramp` of the time and the speed is constant in between."""
    top = 1 / (1 - ramp)
    up, down = np.minimum(share / ramp, 1), np.minimum((1 - share) / ramp, 1)

    def area(x):
        """Integral of ease, the way covered while speeding up."""
        return x**4 * (2.5 - 3 * x + x**2)

    way = top * np.where(
        share < 0.5,
        ramp * area(up) + np.maximum(share - ramp, 0),
        (1 - ramp) - ramp * area(down) - np.maximum(1 - share - ramp, 0),
    )
    speed = top * np.where(share < 0.5, ease(up)[0], ease(down)[0])
    change = top / ramp * np.where(share < 0.5, ease(up)[1], -ease(down)[1])
    return way, speed, change


def one_way(swing, time):
    """Angles in deg with their derivatives while the arm swings from one side to the other."""
    share = np.clip(time / swing.seconds, 0, 1)
    moving = (time > 0) & (time < swing.seconds)
    out = np.zeros((3, len(time), LINKS))
    way, speed, change = travel(share, swing.ramp)
    out[0] = STRETCHED
    out[0][:, 0] = SWING_DEG * (2 * way - 1)
    out[1][:, 0] = 2 * SWING_DEG * speed / swing.seconds * moving
    out[2][:, 0] = 2 * SWING_DEG * change / swing.seconds**2 * moving
    first_half = share < 0.5
    value, slope, bend = ease(np.where(first_half, 2 * share, 2 - 2 * share))
    reach = swing.fold * (FOLDED - STRETCHED)
    out[0] += np.outer(value, reach)
    out[1] += np.outer(np.where(first_half, slope, -slope) * 2 / swing.seconds * moving, reach)
    out[2] += np.outer(bend * 4 / swing.seconds**2 * moving, reach)
    return out


def there_and_back(swing):
    """The swing repeated in both directions, and which samples belong to the one that counts."""
    count = KEPT_EVERY * round((swing.seconds + SETTLE) / SAMPLE_TIME / KEPT_EVERY)
    time = np.arange(count) * SAMPLE_TIME - SETTLE / 2
    there = one_way(swing, time)
    back = there.copy()
    back[:, :, 0] *= -1
    series = np.concatenate([back, there, back][:ROUNDS], axis=1)
    return series, slice(count // KEPT_EVERY, 2 * count // KEPT_EVERY)


def motion_of(swing, minutes):
    (angles, rates, accelerations), counted = there_and_back(swing)
    kept = slice(None, None, KEPT_EVERY)
    recording = Recording(
        minutes=minutes,
        angles=np.deg2rad(angles[kept]),
        rates=np.deg2rad(rates[kept]),
        accelerations=np.deg2rad(accelerations[kept]),
        torques=np.zeros((len(angles[kept]), LINKS)),
        motor_angles=angles,
        twist=np.zeros((len(angles[kept]), 0)),
    )
    return Motion.of(recording), counted


def saved_twins(path, draws):
    """The calibrated joints from results/calibration.npz, with this many draws of each."""
    saved = np.load(path)
    return [
        Calibration(
            JointTwin.restored(joint, saved[f"base{joint}"], saved[f"load{joint}"]),
            saved[f"positions{joint}"][:draws],
            saved[f"coefficients{joint}"][:draws],
        )
        for joint in range(LINKS)
    ]


def motion_torques(twins, motion):
    """Expected torque of every motor and how far off it may be, 95% of the time."""
    expected, margin = [], []
    for calibrated in twins:
        rate = motion.rates_deg[:, calibrated.twin.joint]
        draws, sizes = [], []
        for position, coefficients in zip(
            calibrated.positions, calibrated.coefficients, strict=True
        ):
            shape, miss = unpack(position)
            draws.append(calibrated.twin.matrix(motion, shape) @ coefficients)
            sizes.append(miss.size(rate))
        expected.append(np.mean(draws, axis=0))
        margin.append(1.96 * np.sqrt(np.var(draws, axis=0) + np.mean(np.square(sizes), axis=0)))
    return np.array(expected).T, np.array(margin).T


def swing_torques(twins, swing, minutes):
    """The same for the swing that counts, with the speeds of the motors."""
    motion, counted = motion_of(swing, minutes)
    expected, margin = motion_torques(twins, motion)
    return expected[counted], margin[counted], motion.rates_deg[counted]


@dataclass(frozen=True)
class Limits:
    """The most the robot did in the recordings, for every motor."""

    torque: np.ndarray  # Nm
    rate: np.ndarray  # deg/s

    @classmethod
    def of(cls, recordings):
        torque = np.max([np.abs(r.torques).max(axis=0) for r in recordings], axis=0)
        rate = np.max([np.abs(r.rates).max(axis=0) for r in recordings], axis=0)
        return cls(torque, np.rad2deg(rate))

    def use(self, twins, swing, minutes):
        """Largest share of any limit that the swing may need. Above 1 it is not allowed."""
        expected, margin, rates = swing_torques(twins, swing, minutes)
        torque_share = ((np.abs(expected) + margin) / self.torque).max()
        return max(torque_share, (np.abs(rates) / self.rate).max())


def fastest(twins, limits, minutes, folds, ramps, seconds=(2.0, 12.0), precision=0.02):
    """The shortest allowed swing over all folds and ramps, halving the time range for each."""
    best = None
    for fold in folds:
        for ramp in ramps:
            low, high = seconds[0], best.seconds if best else seconds[1]
            if limits.use(twins, Swing(high, fold, ramp), minutes) > 1:
                continue
            while high - low > precision:
                middle = 0.5 * (low + high)
                if limits.use(twins, Swing(middle, fold, ramp), minutes) > 1:
                    low = middle
                else:
                    high = middle
            best = Swing(high, fold, ramp)
    return best
