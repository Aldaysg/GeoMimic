"""Test models: a mesh-free synthetic humanoid-like tree, and the real robot MJCFs
when available (MorphMimic's vendored X2 Ultra and T2, from the installed package or
from GEOMIMIC_ROBOT_XMLS, a directory containing `agibot_x2_ultra/xmls/x2_ultra.xml`
and `booster_t2/xmls/t2.xml`)."""

from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

# Free base, two 3-joint legs with tilted axes and anchor offsets, a waist with a
# slide joint, two 2-joint arms; full inertias so body_iquat is non-trivial;
# armature and damping on the joints.
SYNTHETIC_XML = """
<mujoco model="synthetic">
  <option gravity="0 0 -9.81"/>
  <default><joint armature="0.01" damping="0.3"/></default>
  <worldbody>
    <body name="pelvis" pos="0 0 1.0" quat="0.99 0.05 0.1 0.02">
      <freejoint/>
      <inertial pos="0.01 -0.02 0.03" mass="5.0" fullinertia="0.08 0.06 0.05 0.004 -0.002 0.003"/>
      <body name="l_thigh" pos="0 0.1 -0.05" quat="0.98 0.1 0 0.15">
        <joint name="l_hip_pitch" axis="0 1 0" pos="0.01 0 0.02" range="-2 2"/>
        <joint name="l_hip_roll" axis="1 0.1 0" pos="0 0 0" range="-1 1"/>
        <inertial pos="0 0 -0.15" mass="3.0" fullinertia="0.04 0.04 0.01 0.001 0.002 -0.001"/>
        <body name="l_shank" pos="0 0 -0.32">
          <joint name="l_knee" axis="0 1 0.2" pos="0 0.01 0" range="0 2.5"/>
          <inertial pos="0.01 0 -0.14" mass="2.0" diaginertia="0.03 0.03 0.005"/>
          <body name="l_foot" pos="0 0 -0.3" quat="0.9 0 0.3 0.1">
            <joint name="l_ankle" axis="0 1 0" range="-1 1"/>
            <inertial pos="0.04 0 -0.02" mass="0.8" fullinertia="0.002 0.004 0.004 0.0001 0.0002 0"/>
          </body>
        </body>
      </body>
      <body name="r_thigh" pos="0 -0.1 -0.05">
        <joint name="r_hip_pitch" axis="0 1 0" range="-2 2"/>
        <joint name="r_hip_roll" axis="1 0 0.1" range="-1 1"/>
        <inertial pos="0 0 -0.15" mass="3.2" diaginertia="0.04 0.04 0.01"/>
        <body name="r_shank" pos="0 0 -0.32" quat="0.97 0 0.2 0">
          <joint name="r_knee" axis="0 1 0" range="0 2.5"/>
          <inertial pos="0 0 -0.14" mass="2.1" diaginertia="0.03 0.03 0.005"/>
          <body name="r_foot" pos="0 0 -0.3">
            <joint name="r_ankle" axis="0 1 0" pos="0.02 0 0" range="-1 1"/>
            <inertial pos="0.04 0 -0.02" mass="0.8" diaginertia="0.002 0.004 0.004"/>
          </body>
        </body>
      </body>
      <body name="torso" pos="0 0 0.1">
        <joint name="waist_yaw" axis="0 0 1" range="-1 1"/>
        <joint name="spine_slide" type="slide" axis="0 0.2 1" range="-0.05 0.05"/>
        <inertial pos="0 0 0.2" mass="8.0" fullinertia="0.2 0.15 0.1 0.01 0 0.02"/>
        <body name="l_arm" pos="0 0.2 0.3" quat="0.95 0.3 0 0">
          <joint name="l_shoulder" axis="0 1 0" range="-3 3"/>
          <inertial pos="0 0 -0.12" mass="1.5" diaginertia="0.01 0.01 0.002"/>
          <body name="l_hand" pos="0 0 -0.25">
            <joint name="l_elbow" axis="0.3 1 0" range="0 2.5"/>
            <inertial pos="0 0 -0.1" mass="0.7" diaginertia="0.004 0.004 0.001"/>
          </body>
        </body>
        <body name="r_arm" pos="0 -0.2 0.3">
          <joint name="r_shoulder" axis="0 1 0" range="-3 3"/>
          <inertial pos="0 0 -0.12" mass="1.5" diaginertia="0.01 0.01 0.002"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


# One joint per body (the depth-batched FK path), with a jointless body and a slide.
SINGLE_JOINT_XML = """
<mujoco model="single_joint">
  <default><joint armature="0.02" damping="0.1"/></default>
  <worldbody>
    <body name="pelvis" pos="0 0 0.9" quat="0.98 0.1 0.05 0.1">
      <freejoint/>
      <inertial pos="0.0 0.01 0.02" mass="6.0" fullinertia="0.09 0.07 0.05 0.003 -0.002 0.001"/>
      <body name="hip" pos="0 0.1 -0.05" quat="0.97 0 0.1 0.2">
        <joint name="hip_pitch" axis="0 1 0.1" pos="0.01 0 0.02" range="-2 2"/>
        <inertial pos="0 0 -0.05" mass="1.0" diaginertia="0.004 0.004 0.002"/>
        <body name="bracket" pos="0 0 -0.05" quat="0.9 0.2 0 0">
          <inertial pos="0 0.01 -0.02" mass="0.3" diaginertia="0.001 0.001 0.001"/>
          <body name="thigh" pos="0 0 -0.02">
            <joint name="hip_roll" axis="1 0 0" pos="0 0.01 0" range="-1 1"/>
            <inertial pos="0 0 -0.15" mass="3.0" fullinertia="0.04 0.04 0.01 0.001 0.002 -0.001"/>
            <body name="shank" pos="0 0 -0.32">
              <joint name="knee" axis="0 1 0" range="0 2.5"/>
              <inertial pos="0.01 0 -0.14" mass="2.0" diaginertia="0.03 0.03 0.005"/>
            </body>
          </body>
        </body>
      </body>
      <body name="spine" pos="0 0 0.1">
        <joint name="spine_slide" type="slide" axis="0 0.2 1" range="-0.05 0.05"/>
        <inertial pos="0 0 0.05" mass="2.0" diaginertia="0.01 0.01 0.01"/>
        <body name="torso" pos="0 0 0.1" quat="0.99 0 0 0.1">
          <joint name="waist_yaw" axis="0 0 1" range="-1 1"/>
          <inertial pos="0 0 0.2" mass="8.0" fullinertia="0.2 0.15 0.1 0.01 0 0.02"/>
          <body name="arm" pos="0 0.2 0.3">
            <joint name="shoulder" axis="0.2 1 0" pos="0 0 0.01" range="-3 3"/>
            <inertial pos="0 0 -0.12" mass="1.5" diaginertia="0.01 0.01 0.002"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def synthetic_model() -> mujoco.MjModel:
  return mujoco.MjModel.from_xml_string(SYNTHETIC_XML)


def robot_xmls() -> dict[str, Path]:
  root = os.environ.get("GEOMIMIC_ROBOT_XMLS")
  if not root:
    try:
      import morphmimic.robots
    except ImportError:
      return {}
    root = Path(morphmimic.robots.__file__).parent
  root = Path(root)
  out = {
    "x2": root / "agibot_x2_ultra/xmls/x2_ultra.xml",
    "t2": root / "booster_t2/xmls/t2.xml",
  }
  return {k: v for k, v in out.items() if v.exists()}


def all_models() -> dict[str, mujoco.MjModel]:
  models = {
    "synthetic": synthetic_model(),
    "single_joint": mujoco.MjModel.from_xml_string(SINGLE_JOINT_XML),
  }
  for name, path in robot_xmls().items():
    models[name] = mujoco.MjModel.from_xml_path(str(path))
  return models


def random_state(
  m: mujoco.MjModel, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Random qpos inside joint ranges (random base pose), qvel and qacc."""
  qpos = m.qpos0.copy()
  for j in range(m.njnt):
    a = m.jnt_qposadr[j]
    t = m.jnt_type[j]
    if t == mujoco.mjtJoint.mjJNT_FREE:
      qpos[a : a + 3] = rng.uniform(-1, 1, 3)
      q = rng.normal(size=4)
      qpos[a + 3 : a + 7] = q / np.linalg.norm(q)
    elif m.jnt_limited[j]:
      lo, hi = m.jnt_range[j]
      qpos[a] = rng.uniform(lo, hi)
    else:
      qpos[a] = rng.uniform(-np.pi, np.pi)
  qvel = rng.normal(scale=2.0, size=m.nv)
  qacc = rng.normal(scale=5.0, size=m.nv)
  return qpos, qvel, qacc
