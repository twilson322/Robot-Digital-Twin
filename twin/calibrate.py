"""Bayesian calibration of one joint's twin.

The model never explains everything. What it misses comes in waves that last for seconds and is
far larger while a joint stands still. Treating it as independent noise would make every answer look
much more certain than it is, so it is modeled too:

    miss(t) = size(t) * w(t),  where w(t) = keep * w(t - 1) + fresh noise

One sample a second is scored. With samples closer together, a wave that lasts for seconds would
only reward matching tiny changes from one sample to the next, and the miss would swallow friction
that the model can explain.

The torque is linear in most coefficients. Those are integrated out exactly, and the remaining few
numbers are sampled with an adaptive Metropolis walk (Haario and others, 2001).

Within one recording this is all there is to know. From one recording to the next the robot changes
a little more than that. So the twin also predicts every recording without having learned from it,
and its ranges grow until they would have held for the worst of them.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.linalg
import scipy.optimize

from .friction import Shape

SAMPLED = (
    "release_deg",
    "sticking_rate",
    "warmup_minutes",
    "keep",
    "moving_miss",
    "standing_miss",
    "standing_rate",
)
MISS_SIZES = [SAMPLED.index("moving_miss"), SAMPLED.index("standing_miss")]
START = np.array([0.003, 2.0, 50.0, 0.5, 0.2, 1.0, 0.5])
# Widths of the priors, as standard deviations of each logarithm (of keep / (1 - keep) for keep).
PRIOR_WIDTH = np.array([1.5, 0.7, 0.5, 1.5, 1.0, 1.0, 0.8])
SCORED_EVERY = 10  # samples, which makes one second
WEAK_PRIOR = 1e-6  # keeps the linear solve stable without moving any answer
STANDING = 0.5  # deg/s below which a joint counts as standing still
TWO_SIDED_95 = 1.96


@dataclass(frozen=True)
class Miss:
    """Size and persistence of what the model leaves out."""

    keep: float
    moving: float  # Nm
    standing: float
    standing_rate: float  # deg/s over which the size changes from one to the other

    def size(self, rate_deg):
        still = np.exp(-np.abs(rate_deg) / self.standing_rate)
        return self.moving + (self.standing - self.moving) * still

    def whiten(self, values, rate_deg):
        """Turns misses into independent numbers of unit size."""
        size = self.size(rate_deg)
        scaled = (values.T / size).T
        out = scaled.copy()
        out[1:] = (scaled[1:] - self.keep * scaled[:-1]) / np.sqrt(1 - self.keep**2)
        return out, -np.log(size).sum() - 0.5 * (len(size) - 1) * np.log(1 - self.keep**2)


def unpack(position):
    values = np.exp(position)
    values[3] = values[3] / (1 + values[3])
    return Shape(*values[:3]), Miss(*values[3:])


def pack(values):
    position = np.log(values)
    position[3] = np.log(values[3] / (1 - values[3]))
    return position


class Posterior:
    """How well a set of numbers explains the recordings, with the linear part solved exactly."""

    def __init__(self, twin, motions, torques):
        self.twin, self.motions = twin, motions
        self.torques = [torque[:, twin.joint] for torque in torques]
        self.center = pack(START)

    def squares(self, position):
        """Normal equations of each recording, with the size of its torques."""
        shape, miss = unpack(position)
        out = []
        for motion, torque in zip(self.motions, self.torques, strict=True):
            scored = motion.scored(self.twin.joint, SCORED_EVERY)
            rate = motion.rates_deg[scored, self.twin.joint]
            stacked = np.column_stack([self.twin.matrix(motion, shape, scored), torque[scored]])
            white, log_scale = miss.whiten(stacked, rate)
            design, target = white[:, :-1], white[:, -1]
            fixed = log_scale - 0.5 * (target @ target) - 0.5 * len(target) * np.log(2 * np.pi)
            out.append((design.T @ design, design.T @ target, fixed))
        return [np.array(part) for part in zip(*out, strict=True)]

    def linear(self, position):
        gram, pull, fixed = (part.sum(axis=0) for part in self.squares(position))
        factor = scipy.linalg.cho_factor(gram + WEAK_PRIOR * np.eye(len(pull)))
        mean = scipy.linalg.cho_solve(factor, pull)
        evidence = fixed - np.log(np.diag(factor[0])).sum() + 0.5 * (pull @ mean)
        return mean, factor, evidence

    def without_each(self, position):
        """The linear answer without each recording in turn."""
        gram, pull, _ = self.squares(position)
        prior = WEAK_PRIOR * np.eye(pull.shape[1])
        return np.linalg.solve(
            gram.sum(axis=0) - gram + prior, (pull.sum(axis=0) - pull)[..., None]
        )[..., 0]

    def __call__(self, position):
        prior = -0.5 * np.sum(((position - self.center) / PRIOR_WIDTH) ** 2)
        if np.any(np.abs(position - self.center) > 6 * PRIOR_WIDTH):
            return -np.inf
        return prior + self.linear(position)[2]


def climb(posterior, random, starts=4):
    """The most likely numbers, from several starts because the posterior has more than one peak."""
    limits = [
        (center - 5 * width, center + 5 * width)
        for center, width in zip(posterior.center, PRIOR_WIDTH, strict=True)
    ]
    best = None
    for start in range(starts):
        shift = 0.7 * PRIOR_WIDTH * random.standard_normal(len(limits)) if start else 0
        found = scipy.optimize.minimize(
            lambda position: -posterior(position),
            posterior.center + shift,
            method="L-BFGS-B",
            bounds=limits,
            options={"eps": 1e-4, "maxiter": 80},
        )
        if best is None or found.fun < best.fun:
            best = found
    return best.x


def walk(posterior, start, steps, random):
    """Adaptive Metropolis. The first third is thrown away."""
    size = len(start)
    position, value = start, posterior(start)
    spread = np.diag((0.03 * PRIOR_WIDTH) ** 2)
    trail, accepted = np.empty((steps, size)), 0
    for step in range(steps):
        if step >= 100 and step % 25 == 0:
            recent = trail[step // 2 : step]
            spread = 2.4**2 / size * np.cov(recent.T) + 1e-10 * np.eye(size)
        trial = random.multivariate_normal(position, spread)
        trial_value = posterior(trial)
        if np.log(random.uniform()) < trial_value - value:
            position, value = trial, trial_value
            accepted += 1
        trail[step] = position
    return trail[steps // 3 :], accepted / steps


def widening(posterior, position, answers):
    """How much wider the moving and the standing range must be to hold 95% of the torques of every
    recording that the twin had not learned from."""
    joint = posterior.twin.joint
    shape, miss = unpack(position)
    needed = []
    for motion, torque, answer in zip(posterior.motions, posterior.torques, answers, strict=True):
        scored = motion.scored(joint, 1)
        rate = motion.rates_deg[scored, joint]
        left = np.abs(torque[scored] - posterior.twin.matrix(motion, shape, scored) @ answer)
        share = left / (TWO_SIDED_95 * miss.size(rate))
        still = np.abs(rate) < STANDING
        needed.append(
            [np.quantile(share[kind], 0.95) if kind.any() else 1.0 for kind in (~still, still)]
        )
    return np.maximum(np.max(needed, axis=0), 1.0)


def agreement(chains):
    """R-hat of split chains: 1 when every part of every chain tells the same story."""
    halves = np.concatenate([np.stack(np.array_split(c, 2)[:2]) for c in trimmed(chains)])
    length = halves.shape[1]
    within = halves.var(axis=1, ddof=1).mean(axis=0)
    between = halves.mean(axis=1).var(axis=0, ddof=1)
    return np.sqrt((length - 1) / length + between / within)


def trimmed(chains):
    even = 2 * (min(map(len, chains)) // 2)
    return [chain[:even] for chain in chains]


@dataclass
class Calibration:
    """Draws from the posterior: sampled positions with the linear answer that goes with each."""

    twin: object
    positions: np.ndarray
    coefficients: np.ndarray
    agreement: np.ndarray | None = None
    acceptance: float | None = None
    wider: np.ndarray | None = None  # moving and standing

    def narrowed(self):
        """The same twin with ranges that were never widened."""
        positions = self.positions.copy()
        positions[:, MISS_SIZES] -= np.log(self.wider)
        return replace(self, positions=positions)

    def predict(self, motion, random):
        """Mean, and draws of the true torque with everything that is not known mixed in."""
        rate = motion.rates_deg[:, self.twin.joint]
        torques, draws = [], []
        for position, coefficients in zip(self.positions, self.coefficients, strict=True):
            shape, miss = unpack(position)
            torque = self.twin.matrix(motion, shape) @ coefficients
            torques.append(torque)
            draws.append(torque + miss.size(rate) * random.standard_normal(len(torque)))
        return np.mean(torques, axis=0), np.array(draws)


def calibrate(twin, motions, torques, random, chains=4, steps=1500, kept=80, robot_changes=True):
    """Without `robot_changes` the ranges only cover what one unchanging robot leaves open."""
    posterior = Posterior(twin, motions, torques)
    best = climb(posterior, random)
    walks = [walk(posterior, best, steps, random) for _ in range(chains)]
    trails = [trail for trail, _ in walks]
    together = np.concatenate(trails)
    positions = together[random.choice(len(together), kept, replace=False)]

    answers = posterior.without_each(best)
    # The jackknife: how far the answers move without one recording shows how far recordings differ.
    apart = np.sqrt((len(answers) - 1) / len(answers)) * (answers - answers.mean(axis=0))
    apart *= robot_changes
    coefficients = []
    for position in positions:
        mean, factor, _ = posterior.linear(position)
        within = scipy.linalg.solve_triangular(
            np.triu(factor[0]), random.standard_normal(len(mean))
        )
        coefficients.append(mean + within + random.standard_normal(len(answers)) @ apart)
    wider = widening(posterior, best, answers) if robot_changes else np.ones(2)
    positions[:, MISS_SIZES] += np.log(wider)
    return Calibration(
        twin,
        positions,
        np.array(coefficients),
        agreement(trails),
        float(np.mean([share for _, share in walks])),
        wider,
    )
