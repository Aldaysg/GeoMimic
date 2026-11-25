"""MorphMimic robots -> geometry layer.

`RobotGeometry.from_registry(name)` builds the `Topology` and `BodyParams` of a
MorphMimic registry robot (g1, x2, t2) from the model mjlab actually simulates
(`Entity(cfg).spec.compile()`: it carries the actuator armature, which the bare MJCF
of the G1 lacks) and the actuator settings of the entity config, and maps MorphMimic's
canonical world-model state [..., 240] and canonical actions [..., 29] to the layer's
native qpos / qvel / actions.

Base pose. The WM state holds canonical joints and body poses, not qpos. D_act needs
only joint positions, joint velocities and actions: τᵀ M̄⁻¹ τ with τ zero on the base
does not depend on where the floating base is (rigid motion of the whole body does not
change the kinetic metric), so the base is put at the identity
(`tests/test_robots.py` checks the invariance). Untracked joints (X2/T2 heads) sit at
their default pose with zero velocity and zero action, as MorphMimic holds them.

Not modelled (small, listed so they are not forgotten): the encoder-bias / joint-
offset and torso-CoM-offset entries of the sim context ξ, actuator delay, joint
frictionloss (X2: 0.3 N·m).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from torch import Tensor

from geomimic.bodies.params import BodyParams
from geomimic.geom import dynamics as dyn
from geomimic.geom.effort import (
  abs_power,
  actuated_to_dof,
  effort,
  normalized_effort,
  pd_torque,
  torque_sq,
)
from geomimic.geom.operational import chol_solve
from geomimic.geom.topology import Topology

# Tracked-body slots of the feet (left, right ankle roll links) in MorphMimic's
# canonical 14-body order (`morphmimic.constants.TRACKED_BODY_NAMES`).
FOOT_SLOTS = (3, 6)


def _regex_lookup(name: str, table: dict[str, float], what: str) -> float:
  hits = [v for k, v in table.items() if re.fullmatch(k, name)]
  if len(hits) != 1:
    raise ValueError(f"joint {name!r} matches {len(hits)} {what} (expected 1)")
  return float(hits[0])


def entity_model(name: str) -> mujoco.MjModel:
  """The MjModel mjlab simulates for registry robot `name`."""
  from mjlab.entity import Entity
  from morphmimic.robots import get_robot

  return Entity(get_robot(name).entity_cfg_fn()).spec.compile()


@dataclass
class RobotGeometry:
  name: str
  model: mujoco.MjModel
  topo: Topology
  params: BodyParams
  perm: Tensor  # [29] canonical slot -> actuated index (model order)
  sign: Tensor  # [29]
  offset: Tensor  # [29]
  native_to_act: Tensor  # [nact] entity joint index (spec.joint_names) of each actuated
  foot_bodies: Tensor  # [2] model body ids of the feet (left, right)
  foot_sole: Tensor  # [2] height of each foot body origin above its sole, at default
  base_qpos: Tensor  # [7] identity base pose used for D_act

  @classmethod
  def from_registry(
    cls,
    name: str,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
  ) -> RobotGeometry:
    from morphmimic.robots import get_robot

    spec = get_robot(name)
    cfg = spec.entity_cfg_fn()
    m = entity_model(name)
    topo = Topology.from_mjmodel(m)
    act_names = [topo.jnt_names[topo.dof_jnt[d].item()] for d in topo.actuated_dofs]

    actuators = cfg.articulation.actuators
    kp, kd, tau_max, scale = [], [], [], []
    for joint in act_names:
      acts = [
        a for a in actuators if any(re.fullmatch(e, joint) for e in a.target_names_expr)
      ]
      if len(acts) != 1:
        raise ValueError(f"{name}: joint {joint!r} matches {len(acts)} actuator configs")
      a = acts[0]
      kp.append(a.stiffness)
      kd.append(a.damping)
      tau_max.append(a.effort_limit)
      scale.append(_regex_lookup(joint, spec.action_scale, f"{name} action-scale keys"))
    q_default = m.key_qpos[0][list(topo.actuated_qpos)] if m.nkey else None
    params = BodyParams.from_mjmodel(
      m, topo, kp=kp, kd=kd, tau_max=tau_max, q_default=q_default,
      action_scale=scale, dtype=torch.float64,
    )

    # Canonical slot -> native (spec.joint_names) -> actuated index in model order.
    to_act = [act_names.index(spec.joint_names[i]) for i in spec.translator.perm]
    feet = [m.body(spec.tracked_bodies[s]).id for s in FOOT_SLOTS]
    sole = _sole_heights(m, feet, spec.foot_geom_regex)

    def t(x, dt=dtype):
      return torch.as_tensor(np.asarray(x), dtype=dt, device=device)

    return cls(
      name=name,
      model=m,
      topo=topo.to(device, dtype),
      params=params.to(device=device, dtype=dtype),
      perm=t(to_act, torch.long),
      sign=t(spec.translator.sign),
      offset=t(spec.translator.offset),
      native_to_act=t([spec.joint_names.index(n) for n in act_names], torch.long),
      foot_bodies=t(feet, torch.long),
      foot_sole=t(sole),
      base_qpos=t([0, 0, 0, 1, 0, 0, 0]),
    )

  # Canonical <-> native.

  def joints_to_act(self, q_canon: Tensor, default: Tensor | None) -> Tensor:
    """Canonical [..., 29] -> actuated [..., nact] (model order): sign·x + offset into
    the mapped slots; unmapped slots get `default` (or 0 when None)."""
    nact = self.topo.nact
    if default is None:
      out = q_canon.new_zeros(*q_canon.shape[:-1], nact)
      vals = self.sign * q_canon
    else:
      out = default.expand(*q_canon.shape[:-1], nact).clone()
      vals = self.sign * q_canon + self.offset
    return out.index_copy(-1, self.perm, vals)

  def qpos(self, joint_pos: Tensor) -> Tensor:
    """Canonical joint positions [..., 29] -> qpos [..., nq], base at the identity."""
    act = self.joints_to_act(joint_pos, self.params.q_default)
    base = self.base_qpos.expand(*joint_pos.shape[:-1], 7)
    out = joint_pos.new_zeros(*joint_pos.shape[:-1], self.topo.nq)
    out = out.index_copy(-1, self.topo.act_qadr, act)
    return torch.cat([base, out[..., 7:]], -1)

  def qvel(self, joint_vel: Tensor) -> Tensor:
    """Canonical joint velocities [..., 29] -> qvel [..., nv], base at rest."""
    act = self.joints_to_act(joint_vel, None)
    return actuated_to_dof(self.topo, act)

  def action(self, action: Tensor) -> Tensor:
    """Canonical action [..., 29] -> actuated [..., nact]; untracked joints 0."""
    return self.joints_to_act(action, None)

  # Effort.

  def foot_jacobian(self, kin: dyn.Kinematics) -> Tensor:
    """Flat-foot contact rows [..., 12, nv]: 6D Jacobians of both foot bodies."""
    pts = kin.xpos[..., self.foot_bodies, :]
    jacp, jacr = dyn.jacobian(kin, self.foot_bodies, pts)
    return torch.cat([jacp, jacr], -2).flatten(-3, -2)

  def effort(
    self,
    joint_pos: Tensor,
    joint_vel: Tensor,
    action: Tensor,
    contact: Tensor | None = None,
  ) -> Tensor:
    """Normalized D_act / (m g²) [...] from canonical joints and action.

    contact None: V2 (τᵀ M⁻¹ τ). contact [..., 2] (left, right foot in contact, 0/1):
    V3 with flat-foot constraints on the feet in contact."""
    q = self.qpos(joint_pos)
    v = self.qvel(joint_vel)
    tau = actuated_to_dof(
      self.topo, pd_torque(self.topo, self.params, q, v, self.action(action))
    )
    kin = dyn.fk(self.topo, self.params, q)
    m = dyn.mass_matrix(self.topo, kin, self.params)
    if contact is None:
      d = effort(m, tau)
    else:
      mask = contact.to(q.dtype).repeat_interleave(6, -1)
      d = effort(m, tau, self.foot_jacobian(kin), mask)
    return normalized_effort(d, self.params)

  def effort_native(
    self, qpos_native_joints: Tensor, qvel_native_joints: Tensor, action: Tensor
  ) -> Tensor:
    """V2 D_act / (m g²) from simulator joint data in entity (spec.joint_names) order,
    as `robot.data.joint_pos/joint_vel`, and the canonical action [..., 29]."""
    idx = self.native_to_act
    q = torch.cat(
      [
        self.base_qpos.expand(*qpos_native_joints.shape[:-1], 7),
        qpos_native_joints[..., idx],
      ],
      -1,
    )
    v = actuated_to_dof(self.topo, qvel_native_joints[..., idx])
    tau = actuated_to_dof(
      self.topo, pd_torque(self.topo, self.params, q, v, self.action(action))
    )
    kin = dyn.fk(self.topo, self.params, q)
    m = dyn.mass_matrix(self.topo, kin, self.params)
    return normalized_effort(effort(m, tau), self.params)


  def baseline_effort(
    self, joint_pos: Tensor, joint_vel: Tensor, action: Tensor, kind: str
  ) -> Tensor:
    """Baseline effort penalties from canonical joints and action: kind "torque"
    (Σ τ² / (m g)²) or "power" (Σ |τ q̇| / (m g)), PD torque as in `effort`."""
    q = self.qpos(joint_pos)
    v = self.qvel(joint_vel)
    tau = pd_torque(self.topo, self.params, q, v, self.action(action))
    if kind == "torque":
      return torque_sq(tau, self.params)
    if kind == "power":
      return abs_power(tau, v[..., self.topo.like(v).act_dadr], self.params)
    raise ValueError(f"unknown baseline effort {kind!r}")

  def efforts_native(
    self,
    qpos_native_joints: Tensor,
    qvel_native_joints: Tensor,
    action: Tensor,
    contact: Tensor | None = None,
    per_joint: bool = False,
  ) -> dict[str, Tensor]:
    """V2 D_act / (m g²), Σ τ² / (m g)² and Σ |τ q̇| / (m g) [...] from simulator joint
    data in entity order and the canonical action (for logging and evaluation); with
    foot `contact` [..., 2] also V3 D_act / (m g²) as "d_act_v3".

    `per_joint` adds per actuated joint [..., nact] (model order, `joint_names`), in SI
    units: "j_tau_sq" τ², "j_pos_power" max(τ q̇, 0), "j_neg_power" min(τ q̇, 0) and
    "j_v2" τ_j (M⁻¹ τ)_j, whose sum over joints is V2 D_act (unnormalized). Copper loss
    is c_j τ_j², so motor electrical energy for any constants c_j follows from these."""
    idx = self.native_to_act
    q = torch.cat(
      [
        self.base_qpos.expand(*qpos_native_joints.shape[:-1], 7),
        qpos_native_joints[..., idx],
      ],
      -1,
    )
    qd = qvel_native_joints[..., idx]
    v = actuated_to_dof(self.topo, qd)
    tau = pd_torque(self.topo, self.params, q, v, self.action(action))
    kin = dyn.fk(self.topo, self.params, q)
    m = dyn.mass_matrix(self.topo, kin, self.params)
    tau_dof = actuated_to_dof(self.topo, tau)
    out = {
      "d_act_norm": normalized_effort(effort(m, tau_dof), self.params),
      "torque_sq": torque_sq(tau, self.params),
      "abs_power": abs_power(tau, qd, self.params),
    }
    if contact is not None:
      mask = contact.to(q.dtype).repeat_interleave(6, -1)
      d3 = effort(m, tau_dof, self.foot_jacobian(kin), mask)
      out["d_act_v3"] = normalized_effort(d3, self.params)
    if per_joint:
      p = tau * qd
      minv_tau = chol_solve(m, tau_dof.unsqueeze(-1)).squeeze(-1)
      out |= {
        "j_tau_sq": tau.square(),
        "j_pos_power": p.clamp_min(0.0),
        "j_neg_power": p.clamp_max(0.0),
        "j_v2": tau * minv_tau[..., self.topo.act_dadr],
      }
    return out

  @property
  def joint_names(self) -> list[str]:
    """Actuated joint names in model order (the order of `pd_torque` and "j_*")."""
    return [self.topo.jnt_names[int(self.topo.dof_jnt[d])] for d in self.topo.actuated_dofs]


def _sole_heights(m: mujoco.MjModel, feet: list[int], foot_regex: str) -> list[float]:
  """Height of each foot body origin above the lowest corner of its collision geoms'
  AABBs, at the keyframe pose (or qpos0)."""
  d = mujoco.MjData(m)
  if m.nkey:
    d.qpos[:] = m.key_qpos[0]
  mujoco.mj_kinematics(m, d)
  out = []
  for b in feet:
    lows = []
    for g in range(m.ngeom):
      if m.geom_bodyid[g] != b or not re.fullmatch(foot_regex, m.geom(g).name or ""):
        continue
      c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
      corners = c + h * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
      world = d.geom_xpos[g] + corners @ d.geom_xmat[g].reshape(3, 3).T
      lows.append(world[:, 2].min())
    if not lows:
      raise ValueError(f"no foot geoms matching {foot_regex!r} on body {m.body(b).name}")
    out.append(float(d.xpos[b, 2] - min(lows)))
  return out


def sim_foot_contacts(
  foot_pos: Tensor, foot_vel: Tensor, foot_sole: Tensor,
  height_tol: float = 0.03, speed_tol: float = 0.3,
) -> Tensor:
  """`reference_contacts`' rule on simulated feet: foot body positions and linear
  velocities [..., 2, 3] (world frame) -> contact labels [..., 2] (0/1)."""
  z = foot_pos[..., 2] - foot_sole
  return ((z < height_tol) & (foot_vel.norm(dim=-1) < speed_tol)).to(foot_pos.dtype)


def reference_contacts(
  ref: Tensor, foot_sole: Tensor, height_tol: float = 0.03, speed_tol: float = 0.3
) -> Tensor:
  """Foot contact labels [..., 2] (0/1) of a reference state [..., 240]: a foot is in
  contact when its sole is within `height_tol` of the ground and its body speed is
  below `speed_tol`. A plain threshold labeller (brief §3.7 starts from SuperMimic's
  thresholds); the HMM-smoothed labeller of Phase 4 replaces it."""
  from morphmimic.model.state import split_state

  parts = split_state(ref)
  slots = list(FOOT_SLOTS)
  z = parts.body_pos[..., slots, 2] - foot_sole
  speed = parts.body_lin_vel[..., slots, :].norm(dim=-1)
  return ((z < height_tol) & (speed < speed_tol)).to(ref.dtype)

