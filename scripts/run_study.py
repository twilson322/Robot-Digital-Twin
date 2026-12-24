"""Runs one study, or all of them, and saves each to results/.

python3 scripts/run_study.py <folder with raw_data> [study ...]
"""

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from twin import gears  # noqa: E402
from twin.calibrate import (  # noqa: E402
    STANDING,
    Posterior,
    calibrate,
    climb,
    unpack,
)
from twin.friction import Shape  # noqa: E402
from twin.masses import possible_arm  # noqa: E402
from twin.model import JointTwin, Motion, Parts, all_twins  # noqa: E402
from twin.recordings import STEP, TWO_SIDED, load_all  # noqa: E402
from twin.robot import LINKS  # noqa: E402
from twin.swing import Limits, fastest, saved_twins, swing_torques  # noqa: E402

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)
WALK_STEPS = 6000
CORES = 2
COLD, WARM = 0, 150  # minutes since the first recording began
SWING_DRAWS = 20
ARM_EVERY = 7  # samples are plenty for the masses
WRIST_STIFFNESS = 2e5  # Nm/rad, assumed, because the wrist has no second encoder
EXCERPT_START, EXCERPT_LENGTH = 30, 60  # s


class Evening:
    """All recordings, split like the benchmark: the last one is only for testing."""

    def __init__(self, folder):
        recordings = load_all(folder)
        motions = [Motion.of(recording) for recording in recordings]
        self.recordings, self.held_out = recordings[:-1], recordings[-1]
        self.motions, self.held_out_motion = motions[:-1], motions[-1]
        self.torques = [recording.torques for recording in self.recordings]

    def twins(self, parts=None):
        return all_twins(self.motions, self.torques, parts)


def save(name, result):
    path = ROOT / "results" / f"{name}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"saved {path.relative_to(ROOT)}", flush=True)


def score(measured, predicted):
    """The benchmark's two scores: R2 in percent and the error in standard deviations."""
    miss = measured - predicted
    return {
        "r2": float(100 * (1 - np.sum(miss**2) / np.sum((measured - measured.mean()) ** 2))),
        "nrmse": float(np.sqrt(np.mean(miss**2)) / measured.std()),
        "miss": float(np.sqrt(np.mean(miss**2))),
    }


def coverage(measured, draws, rate_deg):
    """Share of measurements inside the twin's intervals, moving and standing still."""
    still = np.abs(rate_deg) < STANDING
    out = {"levels": LEVELS, "all": [], "moving": [], "standing": []}
    for level in LEVELS:
        low, high = np.quantile(draws, [0.5 - level / 2, 0.5 + level / 2], axis=0)
        inside = (measured >= low) & (measured <= high)
        out["all"].append(float(inside.mean()))
        out["moving"].append(float(inside[~still].mean()))
        out["standing"].append(float(inside[still].mean()))
    return out


def calibrate_one(evening, twin):
    random = np.random.default_rng([1, twin.joint])
    return calibrate(twin, evening.motions, evening.torques, random, steps=WALK_STEPS)


def calibration(evening):
    """The full twin, joint by joint, tested on the held-out recording."""
    random = np.random.default_rng(1)
    results, saved = [], {}
    twins = evening.twins()
    with ProcessPoolExecutor(CORES) as pool:
        calibrated = list(pool.map(calibrate_one, [evening] * len(twins), twins))
    for twin, found in zip(twins, calibrated, strict=True):
        mean, draws = found.predict(evening.held_out_motion, random)
        _, narrow_draws = found.narrowed().predict(evening.held_out_motion, random)
        measured = evening.held_out.torques[:, twin.joint]
        rate = evening.held_out_motion.rates_deg[:, twin.joint]
        numbers = np.array(
            [[*astuple(shape), *astuple(miss)] for shape, miss in map(unpack, found.positions)]
        )
        results.append(
            {
                "joint": twin.joint + 1,
                **score(measured, mean),
                "torque_range": float(np.ptp(measured)),
                "moving_miss": float(np.std((measured - mean)[np.abs(rate) > STANDING])),
                "coverage": coverage(measured, draws, rate),
                "narrow_coverage": coverage(measured, narrow_draws, rate),
                "agreement": found.agreement.tolist(),
                "acceptance": found.acceptance,
                "wider": found.wider.tolist(),
                "names": twin.names(),
                "coefficients": found.coefficients.mean(axis=0).tolist(),
                "coefficient_spread": found.coefficients.std(axis=0).tolist(),
                "shape_and_miss": numbers.mean(axis=0).tolist(),
                "shape_and_miss_spread": numbers.std(axis=0).tolist(),
            }
        )
        saved[f"positions{twin.joint}"] = found.positions
        saved[f"coefficients{twin.joint}"] = found.coefficients
        saved[f"base{twin.joint}"] = twin.base
        saved[f"load{twin.joint}"] = twin.load_weights
        saved[f"mean{twin.joint}"] = mean
        saved[f"low{twin.joint}"], saved[f"high{twin.joint}"] = np.quantile(
            draws, [0.025, 0.975], axis=0
        )
        print(f"joint {twin.joint + 1}: R2 {results[-1]['r2']:.1f}%", flush=True)
    np.savez_compressed(ROOT / "results" / "calibration.npz", **saved)
    save("calibration", results)


def steps(evening):
    """What each effect is worth, one added at a time, and the same score for the published
    baseline's idea: torque as a plain weighted sum of angles, speeds and accelerations."""
    random = np.random.default_rng(2)
    held_out = evening.held_out

    def linear(recording):
        states = [recording.angles, recording.rates, recording.accelerations]
        return np.hstack([*states, np.ones((len(recording), 1))])

    design = np.concatenate([linear(recording) for recording in evening.recordings])
    weights = np.linalg.lstsq(design, np.concatenate(evening.torques), rcond=None)[0]
    predicted = linear(held_out) @ weights
    results = [
        {
            "name": "Weighted sum",
            "joints": [score(held_out.torques[:, j], predicted[:, j]) for j in range(LINKS)],
        }
    ]
    for name, parts in (
        ("Robot dynamics and simple friction", Parts(False, False)),
        ("Friction with memory", Parts(True, False)),
        ("Warm-up", Parts(True, True)),
    ):
        joints = []
        for twin in evening.twins(parts):
            posterior = Posterior(twin, evening.motions, evening.torques)
            best = climb(posterior, random)
            coefficients, _, evidence = posterior.linear(best)
            shape, _ = unpack(best)
            torque = twin.matrix(evening.held_out_motion, shape) @ coefficients
            joints.append(
                {**score(held_out.torques[:, twin.joint], torque), "evidence": float(evidence)}
            )
        results.append({"name": name, "joints": joints})
        print(name, [round(joint["r2"], 1) for joint in joints], flush=True)
    save("steps", results)


def arm(evening):
    """A set of link masses that a robot could have, for the simulation in Gazebo."""
    twins = saved_twins(ROOT / "results" / "calibration.npz", None)
    motions = [motion.every(ARM_EVERY) for motion in evening.motions]
    torques = np.column_stack(
        [np.concatenate([rigid_torque(found, motion) for motion in motions]) for found in twins]
    )
    found = possible_arm(motions, torques)
    softness = [abs(row["softness"]) for row in study_result("gears")]
    # Motor 1 twists less than its encoders can show, so it gets the stiffer one of the other two.
    softness[0] = min(softness[1:])
    stiffness = [
        *(found.ratios[:TWO_SIDED] / np.deg2rad(softness)),
        *[WRIST_STIFFNESS] * (LINKS - TWO_SIDED),
    ]
    save(
        "arm",
        {
            "bodies": [
                {
                    "mass": body.mass,
                    "center": body.center.tolist(),
                    "inertia": body.inertia.tolist(),
                }
                for body in found.bodies
            ],
            "ratios": found.ratios.tolist(),
            "rotors": found.rotors.tolist(),
            "counterweight": found.counterweight.tolist(),
            "stiffness": stiffness,
            "miss": found.miss.tolist(),
            "spread": torques.std(axis=0).tolist(),
        },
    )


def rigid_torque(calibrated, motion):
    twin = calibrated.twin
    weights = calibrated.coefficients.mean(axis=0)[: twin.base.shape[1]]
    return twin.inertial(motion) @ twin.base @ weights


def study_result(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def excerpt(evening):
    """A minute of the held-out recording for the project page, with the twin's torque split into
    weight and inertia, friction, and friction that grows with speed."""
    twins = saved_twins(ROOT / "results" / "calibration.npz", SWING_DRAWS)
    begin = round(EXCERPT_START / STEP)
    shown = slice(begin, begin + round(EXCERPT_LENGTH / STEP) + 1)
    motion, recording = evening.held_out_motion, evening.held_out
    motors = []
    for calibrated in twins:
        names = calibrated.twin.names()
        kinds = np.array([kind_of(name) for name in names])
        parts = {kind: [] for kind in ("rigid", "friction", "speed")}
        for position, coefficients in zip(
            calibrated.positions, calibrated.coefficients, strict=True
        ):
            pieces = calibrated.twin.matrix(motion, unpack(position)[0], shown) * coefficients
            for kind, found in parts.items():
                found.append(pieces[:, kinds == kind].sum(axis=1))
        motors.append(
            {
                "measured": np.round(recording.torques[shown, calibrated.twin.joint], 3).tolist(),
                **{kind: np.round(np.mean(p, axis=0), 3).tolist() for kind, p in parts.items()},
            }
        )
    angles = np.rad2deg(recording.angles[shown])
    save("excerpt", {"step": STEP, "angles": np.round(angles, 2).tolist(), "motors": motors})


def kind_of(name):
    if name.startswith("viscous"):
        return "speed"
    if name.startswith(("dry", "sticking")):
        return "friction"
    return "rigid"


RANGES = {"changing": True, "steady": False}  # whether they allow for a robot that changes


def halves(evening):
    """Calibrates on odd and on even recordings, to see whether the ranges cover the difference."""
    with ProcessPoolExecutor(CORES) as pool:
        save("halves", list(pool.map(halves_of_joint, [evening] * LINKS, range(LINKS))))


def halves_of_joint(evening, joint):
    random = np.random.default_rng([3, joint])
    twin = JointTwin(joint, evening.motions)
    twin.learn_load(evening.motions, evening.torques)
    names = twin.names()
    shown = [index for index, name in enumerate(names) if not name.startswith("mass")]
    row = {"joint": joint + 1, "names": [names[index] for index in shown]}
    for label, robot_changes in RANGES.items():
        first, second = (
            calibrate(
                twin, evening.motions[part::2], evening.torques[part::2], random,
                chains=2, steps=900, kept=200, robot_changes=robot_changes,
            ).coefficients
            for part in (0, 1)
        )  # fmt: skip
        apart = np.abs(first.mean(axis=0) - second.mean(axis=0))
        expected = np.hypot(first.std(axis=0), second.std(axis=0))
        row[label] = (apart / expected)[shown].tolist()
    print(joint + 1, np.round(row["changing"], 1), np.round(row["steady"], 1), flush=True)
    return row


def known_answer(evening):
    """Replaces the measured torques with ones made by a twin whose numbers are known, with misses
    of the same kind as the measured ones, and checks that calibration finds the numbers again."""
    twins = evening.twins()
    with ProcessPoolExecutor(CORES) as pool:
        save("known_answer", list(pool.map(known_answer_of_joint, [evening] * LINKS, twins)))


def known_answer_of_joint(evening, twin):
    random = np.random.default_rng([4, twin.joint])
    posterior = Posterior(twin, evening.motions, evening.torques)
    true_position = climb(posterior, random)
    true_shape, true_miss = unpack(true_position)
    true_coefficients = posterior.linear(true_position)[0]
    made = []
    for motion in evening.motions:
        torque = np.zeros((len(motion.minutes), LINKS))
        size = true_miss.size(motion.rates_deg[:, twin.joint])
        clean = twin.matrix(motion, true_shape) @ true_coefficients
        torque[:, twin.joint] = clean + size * wave_noise(len(size), true_miss, random)
        made.append(torque)
    row = {"joint": twin.joint + 1, "names": twin.names(), "truth": true_coefficients.tolist()}
    for label, robot_changes in RANGES.items():
        found = calibrate(
            twin, evening.motions, made, random, chains=2, steps=900, kept=400,
            robot_changes=robot_changes,
        )  # fmt: skip
        low, high = np.quantile(found.coefficients, [0.025, 0.975], axis=0)
        row[label] = float(np.mean((true_coefficients >= low) & (true_coefficients <= high)))
    print(twin.joint + 1, row["changing"], row["steady"], flush=True)
    return row


def wave_noise(count, miss, random):
    """Noise whose memory over one second is the one the calibration found."""
    keep = miss.keep**STEP
    fresh = random.standard_normal(count) * np.sqrt(1 - keep**2)
    out = np.empty(count)
    out[0] = random.standard_normal()
    for index in range(1, count):
        out[index] = keep * out[index - 1] + fresh[index]
    return out


def gear_twist(evening):
    twists = [recording.twist for recording in evening.recordings]
    results = []
    for twin in evening.twins()[:TWO_SIDED]:
        found = gears.fit(
            twin, evening.motions, twists, evening.held_out_motion, evening.held_out.twist
        )
        twist = np.concatenate(twists)[:, twin.joint]
        results.append({**found.as_dict(), "joint": twin.joint + 1, "range": float(np.ptp(twist))})
    save("gears", results)


def warm_up(evening):
    """Fits speed friction to each recording on its own, to show the warm-up without assuming it."""
    results = []
    for twin in evening.twins(Parts(True, False)):
        speed_column = twin.names().index("viscous, warm")
        everything = np.concatenate([twin.matrix(m, Shape()) for m in evening.motions])
        torque = np.concatenate([t[:, twin.joint] for t in evening.torques])
        shared = np.linalg.lstsq(everything, torque, rcond=None)[0]
        friction = []
        for motion, torques in zip(evening.motions, evening.torques, strict=True):
            design = twin.matrix(motion, Shape())
            left = torques[:, twin.joint] - design @ shared
            column = design[:, speed_column]
            friction.append(float(shared[speed_column] + column @ left / (column @ column)))
        results.append({"joint": twin.joint + 1, "viscous": friction})
    save(
        "warm_up",
        {"minutes": [float(m.minutes[0]) for m in evening.motions], "joints": results},
    )


def recordings_needed(evening):
    """Accuracy against how much of the evening the twin has seen, newest recordings first."""
    results = []
    for count in (1, 2, 3, 5, 8, len(evening.motions)):
        motions, torques = evening.motions[-count:], evening.torques[-count:]
        joints = []
        for twin in all_twins(motions, torques):
            posterior = Posterior(twin, motions, torques)
            best = climb(posterior, np.random.default_rng(5))
            torque = twin.matrix(evening.held_out_motion, unpack(best)[0])
            predicted = torque @ posterior.linear(best)[0]
            joints.append(score(evening.held_out.torques[:, twin.joint], predicted)["r2"])
        results.append({"recordings": count, "r2": joints})
        print(count, np.round(joints, 1), flush=True)
    save("recordings_needed", results)


def swing(evening):
    """The fastest swing from one side to the other, for a cold and for a warm robot."""
    twins = saved_twins(ROOT / "results" / "calibration.npz", SWING_DRAWS)
    limits = Limits.of([*evening.recordings, evening.held_out])
    folds, ramps = np.arange(0, 1.01, 0.05), np.arange(0.15, 0.51, 0.05)
    results = {
        "torque_limit": limits.torque.tolist(),
        "rate_limit": limits.rate.tolist(),
        "draws": SWING_DRAWS,
    }
    for name, minutes in (("cold", COLD), ("warm", WARM)):
        best = fastest(twins, limits, minutes, folds, ramps)
        stretched = fastest(twins, limits, minutes, [0.0], ramps)
        expected, margin, _ = swing_torques(twins, best, minutes)
        results[name] = {
            "minutes": minutes,
            "best": tuple(best),
            "stretched": tuple(stretched),
            "torque": expected.tolist(),
            "margin": margin.tolist(),
        }
        print(name, best, stretched, flush=True)
    save("swing", results)


STUDIES = {
    study.__name__: study
    for study in (
        gear_twist, warm_up, steps, recordings_needed, calibration, swing, arm, excerpt, halves,
        known_answer,
    )
}  # fmt: skip


def main(folder, *names):
    evening = Evening(folder)
    for name in names or STUDIES:
        began = time.time()
        STUDIES[name](evening)
        print(f"{name} took {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
