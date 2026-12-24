"""The calibrated arm in Gazebo: Gazebo moves the links, the motors here push them."""

import tempfile
from pathlib import Path

import numpy as np
from gz.sim8 import Joint, Model, TestFixture, World, world_entity

from twin.robot import LINKS, Geometry

from .motors import Motors
from .world import STEP, world

REST = np.deg2rad(Geometry().rest_deg)


class GazeboArm:
    """Runs a controller on the arm. The controller gets the time and the angle and speed of the
    motors, and returns the torque of each."""

    def __init__(self, arm, friction, start, controller, unknown):
        with tempfile.NamedTemporaryFile("w", suffix=".sdf", delete=False) as file:
            file.write(world(arm))
        self.path = Path(file.name)
        self.fixture = TestFixture(file.name)
        self.start, self.controller, self.unknown = start, controller, unknown
        self.motors = Motors(arm, friction, start, STEP)
        self.joints, self.log = [], []
        self.fixture.on_pre_update(self.push)
        self.fixture.finalize()

    def find_joints(self, state):
        arm = Model(World(world_entity(state)).model_by_name(state, "arm"))
        self.joints = [Joint(arm.joint_by_name(state, f"joint{n + 1}")) for n in range(LINKS)]
        for joint, angle in zip(self.joints, self.start + REST, strict=True):
            joint.enable_position_check(state, True)
            joint.enable_velocity_check(state, True)
            joint.reset_position(state, [angle])

    def push(self, info, state):
        if not self.joints:
            self.find_joints(state)
            return
        places = [joint.position(state) for joint in self.joints]
        if not all(places):
            return
        angle = np.array([place[0] for place in places]) - REST
        rate = np.array([joint.velocity(state)[0] for joint in self.joints])
        time = len(self.log) * STEP
        torque = self.controller(time, self.motors.angle, self.motors.rate)
        load = self.motors.drive(torque, self.unknown(time), angle, rate)
        for joint, value in zip(self.joints, load, strict=True):
            joint.set_force(state, [value])
        self.log.append((angle, torque))

    def run(self, seconds):
        """Joint angles in rad and motor torques in Nm, one row for every step."""
        self.fixture.server().run(True, round(seconds / STEP) + 2, False)
        self.path.unlink()
        angles, torques = zip(*self.log, strict=True)
        return np.array(angles), np.array(torques)
