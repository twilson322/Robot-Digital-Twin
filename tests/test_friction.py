import numpy as np

from twin.friction import NAMES, Shape, columns, memory


def test_friction_flips_only_after_the_joint_has_moved_back():
    forth = np.linspace(0, 1, 2001)
    pressed = memory(np.concatenate([forth, forth[::-1]]), release_deg=0.01)
    assert pressed[2000] > 0.999
    just_after = pressed[2001 + 10]  # 0.005 degrees back
    assert 0 < just_after < 0.9
    assert pressed[-1] < -0.999


def test_a_joint_that_stands_still_keeps_its_friction():
    pressed = memory(np.concatenate([np.linspace(0, 1, 500), np.ones(5000)]), release_deg=0.01)
    np.testing.assert_allclose(pressed[500:], pressed[499])


def test_only_the_cold_column_fades_as_the_robot_warms_up():
    shape = Shape(warmup_minutes=50)
    rate, pressed, load = np.full(2, 40.0), np.ones(2), np.ones(2)
    cold, warm = columns(rate, pressed, load, np.array([0.0, 50.0]), shape)
    faded = NAMES.index("viscous, extra when cold")
    np.testing.assert_allclose(warm[faded], cold[faded] / np.e)
    np.testing.assert_allclose(np.delete(warm, faded), np.delete(cold, faded))
