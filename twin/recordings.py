"""Loads the measurements of a KUKA KR300 R2500 ultra published by TU Kaiserslautern.

Weigand, Goetz, Ulmen and Ruskowski (2022), DOI 10.26204/data/5, CC BY-SA 4.0. Each of the twelve
recordings holds three different motions, each done twice.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io
import scipy.signal

SAMPLE_TIME = 0.004  # s, of the raw data
KEPT_EVERY = 25  # the benchmark's own scoring uses 10 samples a second
STEP = SAMPLE_TIME * KEPT_EVERY
TWO_SIDED = 3  # joints with an encoder on both sides of the gearbox


@dataclass
class Recording:
    minutes: float  # since the first recording of the evening began
    angles: np.ndarray  # rad, after the gearbox where it is measured there
    rates: np.ndarray
    accelerations: np.ndarray
    torques: np.ndarray  # Nm at the motors
    motor_angles: np.ndarray  # deg, at the full 250 samples a second
    twist: np.ndarray  # deg between motor and arm, for the first three joints

    def __len__(self):
        return len(self.torques)

    def clock(self):
        """Minutes since the evening began, for every sample."""
        return self.minutes + np.arange(len(self)) * STEP / 60


def smoother_sections(cutoff_hz, order=4):
    half_rate = 0.5 / SAMPLE_TIME
    return scipy.signal.butter(order, cutoff_hz / half_rate, output="sos")


def smoother(cutoff_hz, order=4):
    sections = smoother_sections(cutoff_hz, order)
    return lambda signal: scipy.signal.sosfiltfilt(sections, signal, axis=0)


def start_minute(path):
    hour, minute = map(int, re.search(r"_(\d+)H_(\d+)M", path.name).groups())
    return 60 * hour + minute


def load(path, first_minute):
    data = scipy.io.loadmat(path, squeeze_me=True)
    motor = data["q_mot_meas"].T.astype(float)
    arm = data["q_se_meas"].T.astype(float)[:, :TWO_SIDED]
    torque = data["tau_meas"].T.astype(float)
    smooth = smoother(3)
    angles = np.deg2rad(smooth(np.hstack([arm, motor[:, TWO_SIDED:]])))
    rates = np.gradient(angles, SAMPLE_TIME, axis=0)
    accelerations = np.gradient(rates, SAMPLE_TIME, axis=0)
    kept = slice(None, None, KEPT_EVERY)
    return Recording(
        minutes=start_minute(path) - first_minute,
        angles=angles[kept],
        rates=rates[kept],
        accelerations=accelerations[kept],
        torques=smooth(torque)[kept],
        motor_angles=smoother(12, order=2)(motor),
        twist=smooth(arm - motor[:, :TWO_SIDED])[kept],
    )


def load_all(folder):
    """Every recording in the order it was made. The benchmark keeps the last one for testing."""
    paths = sorted(Path(folder).glob("recording_*.mat"), key=start_minute)
    if not paths:
        raise FileNotFoundError(f"no recordings in {folder}, see README.md for the download")
    first = start_minute(paths[0])
    return [load(path, first) for path in paths]
