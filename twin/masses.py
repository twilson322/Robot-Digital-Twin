"""Link masses that a robot could have and that give the twin's torques.

Measurements only show combinations of the 60 mass parameters. A simulator needs every one of them,
with positive masses and inertias that some solid body could have. This picks such a set with a
small convex program (Wensing and others, 2018).
"""

from dataclasses import dataclass

import cvxpy
import numpy as np

from .robot import LINKS, PER_LINK

# Motor torques fix all masses only up to one common factor, which cancels out of every motion. A
# usual gear ratio for this size of arm at joint 2 sets it.
SHOULDER_RATIO = 200.0
LIGHTEST = np.array([100, 60, 40, 15, 10, 5])  # kg
SMALLEST_SPREAD = 0.05  # kg m2, keeps every link thick enough for a simulator's time step
COMPACT = 1e-6  # weight of a mild preference for light links where torque does not show them
ROUNDS = 6
COUNTERBALANCED = 1


@dataclass(frozen=True)
class Body:
    mass: float
    center: np.ndarray  # m, from the joint
    inertia: np.ndarray  # kg m2, about the center


@dataclass(frozen=True)
class Arm:
    bodies: list
    ratios: np.ndarray  # joint torque per motor torque
    rotors: np.ndarray  # inertia of each motor as felt at its joint, kg m2
    counterweight: np.ndarray  # Nm at joint 2, along the sine and the cosine of its angle
    miss: np.ndarray  # Nm at the motors


def spread_matrix(parameters):
    """The 4 by 4 matrix that has to be positive for a link to be a possible body."""
    xx, xy, xz, yy, yz, zz = (parameters[k] for k in range(4, PER_LINK))
    half = 0.5 * (xx + yy + zz)
    return cvxpy.bmat(
        [
            [half - xx, -xy, -xz, parameters[1]],
            [-xy, half - yy, -yz, parameters[2]],
            [-xz, -yz, half - zz, parameters[3]],
            [parameters[1], parameters[2], parameters[3], parameters[0]],
        ]
    )


def possible_arm(motions, torques):
    """Fits one arm to the rigid-body part of all six motor torques at once. The torque of a motor
    and its ratio multiply, so the ratios that weigh the misses come from the round before."""
    regressors = np.concatenate([motion.rigid for motion in motions])
    accelerations = np.concatenate([motion.accelerations for motion in motions])
    angle = np.concatenate([motion.angles[:, COUNTERBALANCED] for motion in motions])
    spring = np.column_stack([np.sin(angle), np.cos(angle)])
    size = torques.std(axis=0)

    parameters = cvxpy.Variable((LINKS, PER_LINK))
    ratios, rotors = cvxpy.Variable(LINKS), cvxpy.Variable(LINKS)
    counterweight = cvxpy.Variable(2)
    limits = [
        ratios[COUNTERBALANCED] == SHOULDER_RATIO,
        parameters[:, 0] >= LIGHTEST,
        rotors >= 0,
        ratios >= 50,
        *(spread_matrix(row) >> SMALLEST_SPREAD * np.eye(4) for row in parameters),
    ]
    earlier = np.full(LINKS, 200.0)
    for _ in range(ROUNDS):
        cost = COMPACT * cvxpy.sum(parameters[:, [0, 4, 7, 9]])
        for joint in range(LINKS):
            columns = [regressors[:, joint], accelerations[:, [joint]], -torques[:, [joint]]]
            unknowns = [cvxpy.vec(parameters, order="C"), rotors[[joint]], ratios[[joint]]]
            if joint == COUNTERBALANCED:
                columns.append(spring)
                unknowns.append(counterweight)
            # The triangle of a QR split gives the same sum of squares with far fewer rows.
            triangle = np.linalg.qr(np.hstack(columns), mode="r")
            scale = earlier[joint] * size[joint] * np.sqrt(len(torques))
            cost += cvxpy.sum_squares(triangle / scale @ cvxpy.hstack(unknowns))
        problem = cvxpy.Problem(cvxpy.Minimize(cost), limits)
        problem.solve(solver="CLARABEL")
        if problem.status not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"no possible arm found: {problem.status}")
        earlier = ratios.value

    felt = regressors @ parameters.value.ravel() + accelerations * rotors.value
    felt[:, COUNTERBALANCED] += spring @ counterweight.value
    miss = np.sqrt(np.mean((felt / ratios.value - torques) ** 2, axis=0))
    bodies = [body_of(row) for row in parameters.value]
    return Arm(bodies, ratios.value, rotors.value, counterweight.value, miss)


def body_of(parameters):
    mass, center = parameters[0], parameters[1:4] / parameters[0]
    xx, xy, xz, yy, yz, zz = parameters[4:]
    about_joint = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    shift = mass * (center @ center * np.eye(3) - np.outer(center, center))
    return Body(mass, center, about_joint - shift)
