import numpy as np
from conftest import swing

from twin.model import base_columns
from twin.robot import GRAVITY, LINKS, PER_LINK, Geometry, regressor, rotations


def points_on_links(seed):
    """A few point masses on every link, and the mass parameters that describe them."""
    random = np.random.default_rng(seed)
    masses = random.uniform(1, 20, (LINKS, 4))
    places = random.uniform(-0.4, 0.4, (LINKS, 4, 3))
    parameters = np.zeros((LINKS, PER_LINK))
    for link in range(LINKS):
        for mass, place in zip(masses[link], places[link], strict=True):
            x, y, z = place
            inertia = mass * np.array(
                [y * y + z * z, -x * y, -x * z, x * x + z * z, -y * z, x * x + y * y]
            )
            parameters[link] += [mass, *(mass * place), *inertia]
    return masses, places, parameters.ravel()


def positions(angles, places, geometry):
    """Where every point mass is, from the chain of joints alone."""
    out = np.empty((len(angles), *places.shape))
    turned = np.tile(np.eye(3), (len(angles), 1, 1))
    joint = np.zeros((len(angles), 3))
    rest = np.deg2rad(geometry.rest_deg)
    chain = zip(geometry.joint_axes(), geometry.joint_offsets(), strict=True)
    for link, (axis, offset) in enumerate(chain):
        joint = joint + turned @ offset
        turned = turned @ rotations(axis, angles[:, link] + rest[link])
        out[:, link] = joint[:, None] + np.einsum("nij,pj->npi", turned, places[link])
    return out


def test_work_of_the_motors_ends_up_as_energy():
    time, angles, rates, accelerations = swing(8, seed=3)
    masses, places, parameters = points_on_links(seed=4)
    torque = regressor(angles, rates, accelerations) @ parameters
    where = positions(angles, places, Geometry())
    speed = np.gradient(where, time, axis=0, edge_order=2)
    energy = np.sum(
        masses * (0.5 * np.sum(speed**2, axis=-1) + GRAVITY * where[..., 2]), axis=(1, 2)
    )
    power = np.sum(torque * rates, axis=1)
    work = np.concatenate([[0], np.cumsum(0.5 * (power[1:] + power[:-1]) * np.diff(time))])
    miss = (energy - energy[0] - work)[2:-2]
    assert np.abs(miss).max() < 1e-3 * np.ptp(energy)


def test_holding_a_stretched_arm_takes_weight_times_distance():
    geometry = Geometry()
    stretched = -np.deg2rad(geometry.rest_deg)[None]
    parameters = np.zeros(LINKS * PER_LINK)
    parameters[5 * PER_LINK] = 100  # kg at the wrist
    torque = regressor(stretched, 0 * stretched, 0 * stretched)[0] @ parameters
    reach = geometry.upper_arm + geometry.forearm
    np.testing.assert_allclose(abs(torque[1]), 100 * GRAVITY * reach)
    np.testing.assert_allclose(torque[0], 0, atol=1e-9)


def test_fewer_mass_combinations_explain_every_torque():
    _, angles, rates, accelerations = swing(20, seed=5)
    rigid = regressor(angles[::10], rates[::10], accelerations[::10])
    parameters = points_on_links(seed=6)[2]
    for joint in range(LINKS):
        base = base_columns(rigid[:, joint])
        assert base.shape[1] < LINKS * PER_LINK
        torque = rigid[:, joint] @ parameters
        design = rigid[:, joint] @ base
        answer = np.linalg.lstsq(design, torque, rcond=None)[0]
        np.testing.assert_allclose(design @ answer, torque, atol=1e-6 * np.abs(torque).max() + 1e-9)
