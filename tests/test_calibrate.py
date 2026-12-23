import numpy as np
import pytest

from twin import gears
from twin.calibrate import Miss, Posterior, agreement, calibrate, pack
from twin.friction import Shape
from twin.model import JointTwin
from twin.recordings import SAMPLE_TIME, smoother
from twin.robot import LINKS

SHAPE = Shape(release_deg=0.004, sticking_rate=2.0, warmup_minutes=50)
MISS = Miss(keep=0.0, moving=0.05, standing=0.05, standing_rate=0.5)
FRICTION = [0.1, 2.0, 0.1, 0.5, 4.0, -0.3, 1.5]  # in the order of friction.NAMES
JOINT = 2


def made_up_evening(make_motion, random):
    """Three recordings of a joint whose numbers are known."""
    motions = [make_motion(seed=seed, minutes=30 * seed) for seed in range(3)]
    twin = JointTwin(JOINT, motions)
    twin.load_weights = random.standard_normal(twin.base.shape[1])
    truth = np.concatenate([random.standard_normal(twin.base.shape[1]), FRICTION])
    torques = []
    for motion in motions:
        torque = np.zeros((len(motion.minutes), LINKS))
        noise = MISS.moving * random.standard_normal(len(torque))
        torque[:, JOINT] = twin.matrix(motion, SHAPE) @ truth + noise
        torques.append(torque)
    return twin, motions, torques, truth


def test_whitening_turns_waves_into_independent_noise():
    random = np.random.default_rng(1)
    miss = Miss(keep=0.8, moving=0.3, standing=2.0, standing_rate=1.0)
    rate = 5 * np.sin(np.arange(200000) / 500)
    wave = np.empty(len(rate))
    wave[0] = random.standard_normal()
    fresh = random.standard_normal(len(rate)) * np.sqrt(1 - 0.8**2)
    for index in range(1, len(rate)):
        wave[index] = 0.8 * wave[index - 1] + fresh[index]
    white, _ = miss.whiten(wave * miss.size(rate), rate)
    assert white.std() == pytest.approx(1, abs=0.01)
    assert abs(np.mean(white[1:] * white[:-1])) < 0.01


def test_the_linear_part_is_solved_exactly(make_motion):
    twin, motions, torques, truth = made_up_evening(make_motion, np.random.default_rng(2))
    noiseless = []
    for motion, torque in zip(motions, torques, strict=True):
        clean = np.zeros_like(torque)
        clean[:, JOINT] = twin.matrix(motion, SHAPE) @ truth
        noiseless.append(clean)
    position = pack(np.array([0.004, 2.0, 50.0, 0.5, 0.05, 0.05, 0.5]))
    found = Posterior(twin, motions, noiseless).linear(position)[0]
    for motion, torque in zip(motions, noiseless, strict=True):
        np.testing.assert_allclose(twin.matrix(motion, SHAPE) @ found, torque[:, JOINT], atol=1e-3)


def test_calibration_finds_known_numbers_again(make_motion):
    random = np.random.default_rng(3)
    twin, motions, torques, truth = made_up_evening(make_motion, random)
    found = calibrate(twin, motions, torques, random, chains=2, steps=900, kept=300)
    apart = np.abs(found.coefficients.mean(axis=0) - truth) / found.coefficients.std(axis=0)
    assert np.mean(apart < 2.5) > 0.9
    assert found.agreement.max() < 1.15


def test_agreement_notices_chains_that_disagree():
    random = np.random.default_rng(4)
    same = [random.standard_normal((1000, 2)) for _ in range(4)]
    apart = [chain + 2 * index for index, chain in enumerate(same)]
    assert agreement(same).max() < 1.02
    assert agreement(apart).min() > 1.5


def test_smoothing_does_not_delay_the_signal():
    time = np.arange(0, 20, SAMPLE_TIME)
    slow = np.sin(2 * np.pi * 0.5 * time)
    noisy = slow + 0.5 * np.sin(2 * np.pi * 40 * time)
    middle = slice(500, -500)
    np.testing.assert_allclose(smoother(3)(noisy)[middle], slow[middle], atol=0.002)


def test_gear_softness_is_found_again(make_motion):
    twin, motions, _, _ = made_up_evening(make_motion, np.random.default_rng(5))
    twin.joint = 1  # an encoder sits on both sides of this gearbox
    twists = []
    for motion in motions:
        twist = np.zeros((len(motion.minutes), 3))
        play = 0.005 * motion.pressed(twin.joint, SHAPE.release_deg)
        twist[:, twin.joint] = 0.002 * twin.load(motion) + play
        twists.append(twist)
    found = gears.fit(twin, motions[:2], twists[:2], motions[2], twists[2], SHAPE)
    assert found.softness == pytest.approx(0.002, rel=1e-3)
    assert found.play == pytest.approx(0.01, rel=1e-3)
