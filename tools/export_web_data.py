"""Writes the twin page's data, its registry entry and README.md from the saved studies.

    python3 tools/export_web_data.py <site page folder> <site projects.json>

Run from the repository root after the studies and tests. It stops if a study no longer supports a
sentence in the templates.
"""

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from page_export import require, study, write

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twin import swing  # noqa: E402
from twin.calibrate import unpack  # noqa: E402
from twin.friction import NAMES as FRICTION  # noqa: E402
from twin.recordings import KEPT_EVERY, SAMPLE_TIME, smoother_sections  # noqa: E402
from twin.robot import GRAVITY, Geometry  # noqa: E402

STUDIES = (
    "calibration",
    "steps",
    "warm_up",
    "recordings_needed",
    "swing",
    "excerpt",
    "halves",
    "known_answer",
    "gazebo",
)
# R2 of the linear model that comes with the data, from its description, in percent.
PUBLISHED = (80.0, -35.7, -62.3, 49.7, 9.6, 68.7)
RANGE = 3  # place of the 95% level in the coverage study
MATCH_MOTORS = (1, 3, 5, 6)
# How far the page's sliders reach, as multiples of the calibrated values, and where they start.
MATCH_MOST = {1: (1.5, 2.4, 1.8), 3: (2.1, 1.6, 2.6), 5: (1.7, 2.2, 3.0), 6: (3.0, 1.4, 1.9)}
MATCH_START = {1: (30, 10, 20), 3: (20, 12, 8), 5: (25, 5, 10), 6: (10, 25, 15)}
MASS = "mass combination"
WARM_MOTORS = (1, 3, 4)


def percent(value, digits=1):
    return f"{value:.{digits}f}%"


def table(columns, rows):
    return {"type": "table", "columns": columns, "rows": rows}


def average(values):
    return sum(values) / len(values)


def step_scores(results, name):
    row = next(row for row in results.steps if row["name"] == name)
    return [joint["r2"] for joint in row["joints"]]


def cooled_share(results, joint):
    """Speed friction of each recording as a percentage of the first one."""
    friction = results.warm_up["joints"][joint - 1]["viscous"]
    return [100 * value / friction[0] for value in friction]


def too_far_apart(results, label):
    """Share of all numbers whose two answers are further apart than two standard errors."""
    apart = [value for row in results.halves for value in row[label]]
    return 100 * average([value > 2 for value in apart])


def known_found(results, label):
    return 100 * average([row[label] for row in results.known_answer])


def worst_angle(results, label):
    return max(attempt[label]["worst_angle"] for attempt in results.gazebo["tries"])


def hardest_use(results):
    """Largest share of a torque limit that any motor needed with the twin's help, in percent."""
    return 100 * max(max(attempt["twin"]["use"]) for attempt in results.gazebo["tries"])


def load_results():
    return SimpleNamespace(**{name: study(name) for name in STUDIES})


def check_claims(results):
    scores = [row["r2"] for row in results.calibration]
    require(min(scores) > 94, "a motor is predicted worse than the page says")
    plain, remembers, warm = (
        average(step_scores(results, name))
        for name in ("Robot dynamics and simple friction", "Friction with memory", "Warm-up")
    )
    require(remembers - plain > 5, "friction memory is no longer the biggest step")
    require(0 < warm - remembers < 1, "the warm-up now matters more, or not at all")
    for motor in WARM_MOTORS:
        require(cooled_share(results, motor)[-1] < 95, f"motor {motor} no longer warms up")
    few, many = results.recordings_needed[0]["r2"], results.recordings_needed[-1]["r2"]
    require(average(many) - average(few) < 0.3, "more recordings now help")
    require(
        max(max(row["agreement"]) for row in results.calibration) < 1.05, "the walks do not agree"
    )
    for weather in ("cold", "warm"):
        require(
            results.swing[weather]["best"][0] < results.swing[weather]["stretched"][0] - 0.3,
            "folding the arm no longer helps",
        )
    require(known_found(results, "changing") > 90, "calibration no longer finds known numbers")
    require(
        too_far_apart(results, "changing") < 10 < too_far_apart(results, "steady"),
        "allowing for a robot that changes no longer explains the halves",
    )
    require(hardest_use(results) < 100, "a motor exceeds its limit in Gazebo")
    require(
        3 * worst_angle(results, "twin") < worst_angle(results, "feedback"),
        "the twin no longer helps in Gazebo",
    )


def accuracy_table(results):
    rows = [
        [
            str(row["joint"]),
            percent(PUBLISHED[row["joint"] - 1]),
            percent(row["r2"]),
            f"{row['miss']:.2f} Nm",
            f"{limit:.1f} Nm",
        ]
        for row, limit in zip(results.calibration, results.swing["torque_limit"], strict=True)
    ]
    return table(
        ["Motor", "Match, published model", "Match, my model", "Typical error", "Largest torque"],
        rows,
    )


def steps_table(results):
    names = {
        "Weighted sum": "Weighted sum of angle, speed and acceleration",
        "Robot dynamics and simple friction": "Physics of the arm, simple friction",
        "Friction with memory": "Friction that depends on the last movement",
        "Warm-up": "Warm-up",
    }
    rows = []
    for key, name in names.items():
        scores = step_scores(results, key)
        rows.append([name, percent(average(scores)), percent(min(scores))])
    return table(["Added one at a time", "Average match", "Worst motor"], rows)


def warm_up_chart(results):
    return {
        "type": "line",
        "x": results.warm_up["minutes"],
        "xLabel": "Minutes since the first recording",
        "yLabel": "Friction at speed, % of the start",
        "digits": 0,
        "xDigits": 0,
        "markers": True,
        "series": [
            {"name": f"Motor {motor}", "y": [round(v, 1) for v in cooled_share(results, motor)]}
            for motor in WARM_MOTORS
        ],
        "xTicks": [0, 30, 60, 90, 120, 150],
        "yRange": [80, 105],
        "yTicks": [80, 85, 90, 95, 100, 105],
    }


def ranges_table(results):
    def share(row, kind):
        return percent(100 * row["coverage"][kind][RANGE], 0)

    return table(
        ["Motor", "All moments", "While moving", "While standing still"],
        [
            [str(row["joint"]), *[share(row, kind) for kind in ("all", "moving", "standing")]]
            for row in results.calibration
        ],
    )


def data_table(results):
    return table(
        ["Recordings", "Minutes", "Average match", "Worst motor"],
        [
            [
                str(row["recordings"]),
                str(6 * row["recordings"]),
                percent(average(row["r2"])),
                percent(min(row["r2"])),
            ]
            for row in results.recordings_needed
        ],
    )


def numbers_table(results):
    return table(
        ["Check", "Should be", "My ranges", "Assuming that the robot never changes"],
        [
            [
                "Simulated robot, share of its true values inside the range",
                "95%",
                *[percent(known_found(results, kind), 0) for kind in ("changing", "steady")],
            ],
            [
                "Model built twice, share of values that disagree",
                "5%",
                *[percent(too_far_apart(results, kind), 0) for kind in ("changing", "steady")],
            ],
        ],
    )


def swing_table(results):
    rows = []
    for key, name in (("cold", "Cold"), ("warm", f"After {results.swing['warm']['minutes']} min")):
        best, stretched = results.swing[key]["best"], results.swing[key]["stretched"]
        rows.append(
            [name, f"{stretched[0]:.2f} s", f"{best[0]:.2f} s", f"{100 * best[1]:.0f}% folded"]
        )
    return table(["Robot", "Arm stretched", "Arm folded halfway", "Best fold"], rows)


def gazebo_table(results):
    rows = []
    for key, name in (("cold", "Cold"), ("warm", f"After {results.swing['warm']['minutes']} min")):
        tries = [attempt for attempt in results.gazebo["tries"] if attempt["weather"] == key]
        for label, steering in (("feedback", "Feedback alone"), ("twin", "With the model")):
            angles = [attempt[label]["worst_angle"] for attempt in tries]
            use = max(max(attempt[label]["use"]) for attempt in tries)
            rows.append(
                [name, steering, f"{average(angles):.2f}°", f"{max(angles):.2f}°"]
                + [percent(100 * use, 0)]
            )
    return table(["Robot", "Steering", "Average error", "Worst error", "Hardest motor"], rows)


def numbers_for_text(results):
    calibration = results.calibration
    scores = [row["r2"] for row in calibration]
    plain = average(step_scores(results, "Robot dynamics and simple friction"))
    remembers = average(step_scores(results, "Friction with memory"))
    warm = average(step_scores(results, "Warm-up"))
    still = [100 * row["coverage"]["standing"][RANGE] for row in calibration]
    everywhere = [100 * row["coverage"]["all"][RANGE] for row in calibration]
    cold, hot = results.swing["cold"], results.swing["warm"]
    return {
        "average": percent(average(scores)),
        "worst": percent(min(scores)),
        "worstMotor": str(scores.index(min(scores)) + 1),
        "published": percent(average(PUBLISHED)),
        "inRange": percent(average(everywhere), 0),
        "inRangeLow": percent(min(everywhere), 0),
        "inRangeHigh": percent(max(everywhere), 0),
        "stillLow": percent(min(still), 0),
        "stillNarrow": percent(
            100 * min(row["narrow_coverage"]["standing"][RANGE] for row in calibration), 0
        ),
        "plain": percent(plain),
        "remembers": percent(remembers),
        "warmedUp": percent(warm),
        "cooler": f"{100 - cooled_share(results, 1)[-1]:.0f}",
        "warmMinutes": f"{results.warm_up['minutes'][-1]:.0f}",
        "oneRecording": percent(average(results.recordings_needed[0]["r2"])),
        "allRecordings": percent(average(results.recordings_needed[-1]["r2"])),
        "recordings": str(results.recordings_needed[-1]["recordings"]),
        "coldBest": f"{cold['best'][0]:.1f}",
        "coldStretched": f"{cold['stretched'][0]:.1f}",
        "warmBest": f"{hot['best'][0]:.1f}",
        "foldGain": f"{cold['stretched'][0] - cold['best'][0]:.1f}",
        "warmGain": f"{cold['best'][0] - hot['best'][0]:.2f}",
        "knownChanging": percent(known_found(results, "changing"), 0),
        "knownSteady": percent(known_found(results, "steady"), 0),
        "halvesChanging": percent(too_far_apart(results, "changing"), 0),
        "halvesSteady": percent(too_far_apart(results, "steady"), 0),
        "gazeboTries": str(len(results.gazebo["tries"])),
        "gazeboFeedback": f"{worst_angle(results, 'feedback'):.1f}",
        "gazeboTwin": f"{math.ceil(10 * worst_angle(results, 'twin')) / 10:.1f}",
        "gazeboUse": percent(hardest_use(results), 0),
        "gazeboPhysics": percent(
            100
            * max(
                miss / spread
                for miss, spread in zip(
                    results.gazebo["physics"]["miss"],
                    results.gazebo["physics"]["spread"],
                    strict=True,
                )
            ),
            0,
        ),
        "agreement": f"{max(max(row['agreement']) for row in calibration):.2f}",
    }


def robot_description():
    geometry = Geometry()
    return {
        "axes": geometry.joint_axes().tolist(),
        "offsets": geometry.joint_offsets().tolist(),
        "rest": geometry.rest_deg,
        "gravity": GRAVITY,
        "body": "#DE6F1C",
        "dark": "#22362E",
    }


def shorten(values):
    return [float(f"{value:.6g}") for value in values]


def browser_twin(results):
    """Everything the page needs to predict torque on its own."""
    joints = []
    for calibrated in swing.saved_twins("results/calibration.npz", results.swing["draws"]):
        twin, names = calibrated.twin, calibrated.twin.names()
        size = sum(name.startswith(MASS) for name in names)
        draws = []
        for position, coefficients in zip(
            calibrated.positions, calibrated.coefficients, strict=True
        ):
            shape, miss = unpack(position)
            draw = {
                "shape": shorten(asdict(shape).values()),
                "miss": shorten([miss.moving, miss.standing, miss.standing_rate]),
                "mass": shorten(twin.base @ coefficients[:size]),
                "friction": shorten(coefficients[size : size + len(FRICTION)]),
            }
            if twin.has_spring():
                draw["spring"] = shorten(coefficients[size + len(FRICTION) :])
            draws.append(draw)
        joints.append({"load": shorten(twin.base @ twin.load_weights), "draws": draws})
    return {
        "robot": robot_description(),
        "sampleTime": SAMPLE_TIME,
        "keptEvery": KEPT_EVERY,
        "settle": swing.SETTLE,
        "sections": smoother_sections(3).tolist(),
        "limits": {
            "torque": results.swing["torque_limit"],
            "rate": results.swing["rate_limit"],
        },
        "joints": joints,
    }


def page_settings(results):
    """What the page's stations start with, and what its model check compares with."""
    excerpt = results.excerpt
    measured = np.array([motor["measured"] for motor in excerpt["motors"]]).T
    use = np.abs(measured) / results.swing["torque_limit"]
    return {
        "robot": robot_description(),
        "recording": {
            "step": excerpt["step"],
            "angles": excerpt["angles"],
            "use": np.round(use, 3).tolist(),
        },
        "match": {
            "step": excerpt["step"],
            "motors": {
                str(motor): {
                    **excerpt["motors"][motor - 1],
                    "most": MATCH_MOST[motor],
                    "start": MATCH_START[motor],
                }
                for motor in MATCH_MOTORS
            },
        },
        "swing": {
            "start": {"seconds": 6.5, "fold": 0, "ramp": 0.25},
            "minutes": {key: results.swing[key]["minutes"] for key in ("cold", "warm")},
            # The page's slider moves in tenths of a second.
            "fastest": {
                key: math.ceil(10 * results.swing[key]["best"][0]) / 10 for key in ("cold", "warm")
            },
        },
        "check": {
            key: {name: results.swing[key][name] for name in ("best", "torque", "margin")}
            for key in ("cold", "warm")
        },
    }


def main(site_folder, registry_path):
    results = load_results()
    check_claims(results)
    charts = {
        "accuracy": accuracy_table(results),
        "steps": steps_table(results),
        "warm": warm_up_chart(results),
        "ranges": ranges_table(results),
        "numbers": numbers_table(results),
        "data": data_table(results),
        "swing": swing_table(results),
        "gazebo": gazebo_table(results),
    }
    write(
        "robot-digital-twin",
        site_folder,
        registry_path,
        numbers_for_text(results),
        charts,
        page_settings(results),
    )
    twin = json.dumps(browser_twin(results), separators=(",", ":"))
    (Path(site_folder) / "data" / "twin.json").write_text(twin + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
