import numpy as np

from twin.masses import SHOULDER_RATIO, possible_arm


def made_up_arm():
    """Mass parameters of six solid balls, each a little ahead of its joint."""
    rows = []
    for mass, ahead in zip(
        [200, 150, 120, 60, 40, 20], [0.0, 0.5, 0.3, 0.2, 0.1, 0.1], strict=True
    ):
        center = np.array([ahead, 0.0, 0.05])
        about_joint = mass * (0.02 + center @ center) * np.eye(3) - mass * np.outer(center, center)
        rows.append([mass, *(mass * center), *about_joint[np.triu_indices(3)]])
    return np.array(rows)


def test_masses_give_the_torques_they_were_made_from(make_motion):
    motion = make_motion(seconds=60)
    masses, rotors = made_up_arm(), np.array([700, 800, 600, 80, 100, 20])
    ratios = np.array([190, SHOULDER_RATIO, 180, 160, 170, 90])
    torques = (motion.rigid @ masses.ravel() + motion.accelerations * rotors) / ratios
    found = possible_arm([motion], torques)
    assert np.all(found.miss < 0.01 * torques.std(axis=0))
    for body in found.bodies:
        spread = np.linalg.eigvalsh(body.inertia)
        assert body.mass > 0 and spread[0] > 0
        assert spread[0] + spread[1] >= spread[2] * (1 - 1e-6)  # true of every solid body


def test_an_impossible_arm_is_not_copied(make_motion):
    motion = make_motion(seconds=60)
    masses = made_up_arm()
    masses[3, 4:] *= -1
    torques = (motion.rigid @ masses.ravel()) / 150
    found = possible_arm([motion], torques)
    assert found.miss[3] > 0.02 * torques[:, 3].std()
    assert all(np.linalg.eigvalsh(body.inertia)[0] > 0 for body in found.bodies)
