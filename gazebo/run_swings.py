"""Tries the planned swings on robots in Gazebo before anyone would on the machine.

    python3 -m gazebo.run_swings

Every robot is another draw from the calibration, with misses of the size that the twin admits to.
Each one does the swing twice: steered by feedback alone, and with the twin's torque added.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from twin.calibrate import unpack
from twin.friction import NAMES
from twin.recordings import KEPT_EVERY, SAMPLE_TIME, smoother
from twin.recordings import STEP as KEPT_STEP
from twin.robot import LINKS, regressor
from twin.swing import Swing, motion_of, motion_torques, saved_twins, there_and_back

from .arm import GazeboArm
from .motors import Friction
from .world import STEP

RESULTS = Path(__file__).resolve().parent.parent / "results"
ROBOTS = 12
CORES = 2
BANDWIDTH = 12.0  # rad/s of the feedback
DAMPING_SHARE = 0.8
LINK_INERTIA = np.array([800, 600, 250, 10, 8, 1.5])  # kg m2, rough, to size the feedback
SAMPLED = round(SAMPLE_TIME / STEP)


class Plan:
    """The planned motion and the torque the twin expects for it, readable at any time."""

    def __init__(self, twins, swing, minutes):
        (angles, rates, _), counted = there_and_back(swing)
        self.time = np.arange(len(angles)) * SAMPLE_TIME
        self.angles, self.rates = np.deg2rad(angles), np.deg2rad(rates)
        self.counted = slice(counted.start * KEPT_EVERY, counted.stop * KEPT_EVERY)
        self.kept_time = np.arange(len(angles[::KEPT_EVERY])) * KEPT_STEP
        self.motion = motion_of(swing, minutes)[0]
        self.torques = motion_torques(twins, self.motion)[0]

    def at(self, time):
        index = min(round(time / SAMPLE_TIME), len(self.time) - 1)
        torque = [np.interp(time, self.kept_time, row) for row in self.torques.T]
        return self.angles[index], self.rates[index], np.array(torque)


def different_masses(twins, index, motion):
    """Extra torque that the masses of this robot need, compared with the average of all draws. They
    belong to its friction, because the measurements only fix the two together."""
    extra = []
    for calibrated in twins:
        twin = calibrated.twin
        size = twin.base.shape[1]
        apart = calibrated.coefficients[index] - calibrated.coefficients.mean(axis=0)
        extra.append(twin.inertial(motion) @ twin.base @ apart[:size])
    return np.array(extra)


def draw_robot(twins, index, minutes, random):
    """One robot that the measurements allow, and how large the twin's misses are on it."""
    shapes, misses, coefficients = [], [], []
    for calibrated in twins:
        shape, miss = unpack(calibrated.positions[index])
        shapes.append(shape.as_array())
        misses.append(miss)
        size = calibrated.twin.base.shape[1]
        coefficients.append(calibrated.coefficients[index][size:])
    friction = Friction(
        *np.array(shapes).T,
        coefficients=np.array([row[: len(NAMES)] for row in coefficients]),
        spring=coefficients[1][len(NAMES) :],
        minutes=minutes,
    )
    return friction, [Wave(miss, random) for miss in misses]


class Wave:
    """What the twin cannot explain: a slow random wave, larger while a motor stands still."""

    def __init__(self, miss, random, seconds=60):
        self.miss = miss
        self.values = np.empty(seconds)
        self.values[0] = random.standard_normal()
        for second in range(1, seconds):
            fresh = np.sqrt(1 - miss.keep**2) * random.standard_normal()
            self.values[second] = miss.keep * self.values[second - 1] + fresh

    def at(self, time, rate_deg):
        height = np.interp(time, np.arange(len(self.values)), self.values)
        return height * self.miss.size(rate_deg)


def attempt(arm, twins, plan, index, minutes, helped):
    friction, waves = draw_robot(twins, index, minutes, np.random.default_rng(index))
    inertia = np.array(arm["rotors"]) + LINK_INERTIA
    ratios = np.array(arm["ratios"])
    pull = inertia * BANDWIDTH**2 / ratios
    brake = 2 * DAMPING_SHARE * inertia * BANDWIDTH / ratios

    def controller(time, angle, rate):
        wanted_angle, wanted_rate, expected = plan.at(time)
        feedback = pull * (wanted_angle - angle) + brake * (wanted_rate - rate)
        return feedback + expected * helped

    masses = different_masses(twins, index, plan.motion)

    def unknown(time):
        rates = np.rad2deg(plan.at(time)[1])
        wave = [wave.at(time, rate) for wave, rate in zip(waves, rates, strict=True)]
        return wave + np.array([np.interp(time, plan.kept_time, row) for row in masses])

    robot = GazeboArm(arm, friction, plan.angles[0], controller, unknown)
    angles, torques = robot.run(plan.time[-1])
    angles, torques = angles[::SAMPLED], smoother(3)(torques[::SAMPLED])
    counted = slice(plan.counted.start, min(plan.counted.stop, len(angles)))
    miss = np.rad2deg(angles[counted] - plan.angles[counted])
    return miss, torques[counted]


def try_robot(job):
    name, index = job
    arm = json.loads((RESULTS / "arm.json").read_text())
    planned = json.loads((RESULTS / "swing.json").read_text())
    twins = saved_twins(RESULTS / "calibration.npz", planned["draws"])
    minutes = planned[name]["minutes"]
    plan = Plan(twins, Swing(*planned[name]["best"]), minutes)
    row = {"weather": name, "robot": index}
    for helped, label in ((0, "feedback"), (1, "twin")):
        miss, torques = attempt(arm, twins, plan, index, minutes, helped)
        use = np.abs(torques).max(axis=0) / planned["torque_limit"]
        row[label] = {
            "worst_angle": float(np.abs(miss).max()),
            "use": use.tolist(),
            "angle": np.abs(miss).max(axis=0).tolist(),
        }
    print(
        f"{name} robot {index}: {row['feedback']['worst_angle']:.2f} deg with feedback alone, "
        f"{row['twin']['worst_angle']:.2f} deg with the twin",
        flush=True,
    )
    return row


def compare_physics():
    """Lets a frictionless arm swing in Gazebo and asks the twin's own dynamics for the torques that
    this motion needs."""
    arm = json.loads((RESULTS / "arm.json").read_text())
    # A stiff gearbox and no counterweight leave nothing but the arm's own dynamics to compare.
    arm |= {"counterweight": [0.0, 0.0]}
    free = Friction(
        np.ones(LINKS), np.ones(LINKS), np.ones(LINKS), np.zeros((LINKS, 7)), np.zeros(2), 0
    )
    turning, size = (
        np.array([1.1, 0.9, 1.3, 1.7, 1.5, 1.9]),
        np.array([0.5, 0.2, 0.25, 0.5, 0.4, 0.6]),
    )
    ratios = np.array(arm["ratios"])
    inertia = np.array(arm["rotors"]) + LINK_INERTIA

    def controller(time, angle, rate):
        ahead = size * (1 - np.cos(turning * time))
        speed = size * turning * np.sin(turning * time)
        return inertia / ratios * (30**2 * (ahead - angle) + 48 * (speed - rate))

    robot = GazeboArm(arm, free, np.zeros(LINKS), controller, lambda time: 0.0)
    angles, torques = robot.run(12.0)
    smooth = smoother(3)
    angles, torques = smooth(angles[::SAMPLED]), smooth(torques[::SAMPLED])
    rates = np.gradient(angles, SAMPLE_TIME, axis=0)
    accelerations = np.gradient(rates, SAMPLE_TIME, axis=0)
    middle = slice(500, -250)
    masses = np.concatenate([about_joint(body) for body in arm["bodies"]])
    needed = regressor(angles[middle], rates[middle], accelerations[middle]) @ masses
    needed = (needed + accelerations[middle] * arm["rotors"]) / ratios
    miss = np.sqrt(np.mean((needed - torques[middle]) ** 2, axis=0))
    return {"miss": miss.tolist(), "spread": torques[middle].std(axis=0).tolist()}


def about_joint(body):
    mass, center, inertia = body["mass"], np.array(body["center"]), np.array(body["inertia"])
    moved = inertia + mass * (center @ center * np.eye(3) - np.outer(center, center))
    return np.concatenate([[mass], mass * center, moved[np.triu_indices(3)]])


def main():
    physics = compare_physics()
    print(
        "Gazebo against the twin's dynamics",
        np.round(physics["miss"], 4),
        np.round(physics["spread"], 3),
        flush=True,
    )
    jobs = [(name, index) for name in ("cold", "warm") for index in range(ROBOTS)]
    with ProcessPoolExecutor(CORES) as pool:
        tries = list(pool.map(try_robot, jobs))
    result = {"robots": ROBOTS, "physics": physics, "tries": tries}
    (RESULTS / "gazebo.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
