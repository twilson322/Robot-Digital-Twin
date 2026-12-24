"""Writes the arm as a Gazebo world, from the masses that the calibration found."""

import numpy as np

from twin.robot import LINKS, Geometry

STEP = 0.0005  # s
THICK = (0.30, 0.16, 0.14, 0.10, 0.08, 0.06)  # m, only to look at


def world(arm):
    joints = "\n".join(joint(index) for index in range(LINKS))
    links = "\n".join(link(index, body) for index, body in enumerate(arm["bodies"]))
    return f"""<?xml version="1.0"?>
<sdf version="1.10">
  <world name="hall">
    <physics name="fine" type="dart">
      <max_step_size>{STEP}</max_step_size>
      <real_time_factor>0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <light type="directional" name="sun"><direction>-0.5 0.4 -0.9</direction></light>
    <model name="arm">
      <self_collide>false</self_collide>
      <joint name="bolts" type="fixed"><parent>world</parent><child>base</child></joint>
      <link name="base"/>
{links}
{joints}
    </model>
  </world>
</sdf>
"""


def numbers(values):
    return " ".join(f"{value:.9g}" for value in values)


def link(index, body):
    place = Geometry().joint_offsets()[: index + 1].sum(axis=0)
    ahead = [*Geometry().joint_offsets()[1:], np.array([0.2, 0, 0])][index]
    inertia = np.array(body["inertia"])
    names = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
    values = inertia[np.triu_indices(3)]
    terms = "".join(f"<{n}>{v:.9g}</{n}>" for n, v in zip(names, values, strict=True))
    length = np.linalg.norm(ahead)
    shape = ""
    if length > 0:
        pitch, yaw = np.arccos(ahead[2] / length), np.arctan2(ahead[1], ahead[0])
        pose = numbers([*(ahead / 2), 0, pitch, yaw])
        shape = f"""
        <visual name="shape"><pose>{pose}</pose><geometry><capsule>
          <radius>{THICK[index]}</radius><length>{length:.4g}</length>
        </capsule></geometry></visual>"""
    return f"""      <link name="link{index + 1}">
        <pose>{numbers(place)} 0 0 0</pose>
        <inertial>
          <pose>{numbers(body["center"])} 0 0 0</pose>
          <mass>{body["mass"]:.9g}</mass><inertia>{terms}</inertia>
        </inertial>{shape}
      </link>"""


def joint(index):
    before = f"link{index}" if index else "base"
    return f"""      <joint name="joint{index + 1}" type="revolute">
        <parent>{before}</parent><child>link{index + 1}</child>
        <axis><xyz>{numbers(Geometry().joint_axes()[index])}</xyz></axis>
      </joint>"""
