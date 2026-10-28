"""Batched, differentiable rigid-body dynamics matching MuJoCo's conventions.

Conventions (brief §5.1): qpos/qvel as MuJoCo — free joint qpos = (pos, quat wxyz),
qvel = (world linear velocity of the body origin, body-frame angular velocity); hinge
angles are relative to `qpos0`. `mass_matrix` equals `mj_fullM` (armature included),
`rnea(..., qacc=0)` equals `qfrc_bias` = C(q, q̇)q̇ + g(q), `jacobian` equals `mj_jac`
(world-frame jacp, jacr).

Implementation: per-dof motion vectors S_d in world-origin Plücker coordinates and
static ancestor masks. Body Jacobians are mask ⊙ S; M is CRBA with composite inertias
from a subtree-mask contraction; the RNEA passes are masked sums instead of tree
recursions. Forward kinematics runs one tree depth level at a time (≈10 steps for a
humanoid), so there is no per-body Python loop on the hot path.

All functions broadcast over leading batch dims of params and configurations.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from geomimic.bodies.params import BodyParams
from geomimic.geom import spatial as sp
from geomimic.geom.topology import DOF_HINGE, Topology

@dataclass
class Kinematics:
  """Output of `fk`; world frame throughout."""

  xpos: Tensor  # [..., nbody, 3] body frame origins
  xquat: Tensor  # [..., nbody, 4]
  xipos: Tensor  # [..., nbody, 3] centres of mass
  ximat: Tensor  # [..., nbody, 3, 3] principal inertia frames
  cinert: Tensor  # [..., nbody, 3, 3] rotational inertia about the com, world-aligned
  mass: Tensor  # [..., nbody]
  sinert: Tensor  # [..., nbody, 6, 6] spatial inertia at the world origin
  dof_motion: Tensor  # [..., nv, 6] S_d = [ω_d; v_d] at the world origin
  mask: Tensor  # [nbody, nv]

  @property
  def xmat(self) -> Tensor:
    return sp.quat_to_mat(self.xquat)

def fk(topo: Topology, p: BodyParams, qpos: Tensor, batched: bool = True) -> Kinematics:
  """Forward kinematics as `mj_kinematics`, plus per-dof motion vectors.

  With `batched` (default) and a tree of at most one joint per body, bodies are
  processed one depth level at a time; otherwise one body at a time.
  """
  batch = torch.broadcast_shapes(qpos.shape[:-1], p.batch_shape)
  nb = len(p.batch_shape)
  p = p.map(lambda t: t.expand(*batch, *t.shape[nb:]))
  qpos = qpos.expand(*batch, qpos.shape[-1])
  topo = topo.like(qpos)
  if batched and topo.levels is not None:
    xpos, xquat, xaxis, xanchor = _fk_levels(topo, p, qpos)
  else:
    xpos, xquat, xaxis, xanchor = _fk_loop(topo, p, qpos)
  motion = _dof_motion(topo, xpos, xquat, xaxis, xanchor)
  xipos = xpos + sp.quat_rotate(xquat, p.body_ipos)
  ximat = sp.quat_to_mat(sp.quat_mul(xquat, p.body_iquat))
  cinert = sp.mm(ximat * p.body_inertia.unsqueeze(-2), ximat.transpose(-1, -2))
  return Kinematics(
    xpos=xpos,
    xquat=xquat,
    xipos=xipos,
    ximat=ximat,
    cinert=cinert,
    mass=p.body_mass,
    sinert=sp.spatial_inertia(p.body_mass, xipos, cinert),
    dof_motion=motion,
    mask=topo.body_dof_mask,
  )

def _identity(qpos: Tensor, n: int) -> tuple[Tensor, Tensor]:
  pos = qpos.new_zeros(*qpos.shape[:-1], n, 3)
  quat = qpos.new_zeros(*qpos.shape[:-1], n, 4)
  quat[..., 0] = 1.0
  return pos, quat

def _free_pose(topo: Topology, qpos: Tensor) -> tuple[Tensor, Tensor]:
  a = topo.jnt_qposadr[topo.body_jnts[topo.free_body][0]]
  return qpos[..., a : a + 3], sp.quat_normalize(qpos[..., a + 3 : a + 7])

def _fk_levels(topo: Topology, p: BodyParams, qpos: Tensor):
  pos0, quat0 = _identity(qpos, 1)
  pos_chunks, quat_chunks = [pos0], [quat0]
  if topo.free_body is not None:
    fpos, fquat = _free_pose(topo, qpos)
    pos_chunks.append(fpos.unsqueeze(-2))
    quat_chunks.append(fquat.unsqueeze(-2))
  ax_chunks, an_chunks = [], []
  for lv in topo.levels:
    all_pos = torch.cat(pos_chunks, -2)
    all_quat = torch.cat(quat_chunks, -2)
    par_pos = all_pos[..., lv.parent_slot, :]
    par_quat = all_quat[..., lv.parent_slot, :]
    pos = par_pos + sp.quat_rotate(par_quat, p.body_pos[..., lv.bodies, :])
    quat = sp.quat_mul(par_quat, p.body_quat[..., lv.bodies, :])
    axis = p.jnt_axis[..., lv.jnt, :]
    jpos = p.jnt_pos[..., lv.jnt, :] * lv.has_jnt.unsqueeze(-1)
    xaxis = sp.quat_rotate(quat, axis)
    xanchor = sp.quat_rotate(quat, jpos) + pos
    angle = (qpos[..., lv.qadr] - p.qpos0[..., lv.qadr]) * lv.has_jnt
    quat = sp.quat_mul(quat, sp.axis_angle_quat(axis, angle * (1.0 - lv.slide)))
    pos = xanchor - sp.quat_rotate(quat, jpos) + xaxis * (angle * lv.slide).unsqueeze(-1)
    pos_chunks.append(pos)
    quat_chunks.append(quat)
    ax_chunks.append(xaxis)
    an_chunks.append(xanchor)
  xpos = torch.cat(pos_chunks, -2)[..., topo.level_inv, :]
  xquat = torch.cat(quat_chunks, -2)[..., topo.level_inv, :]
  xaxis = torch.cat(ax_chunks, -2)[..., topo.jnt_slot, :]
  xanchor = torch.cat(an_chunks, -2)[..., topo.jnt_slot, :]
  return xpos, xquat, xaxis, xanchor

def _fk_loop(topo: Topology, p: BodyParams, qpos: Tensor):
  pos0, quat0 = _identity(qpos, 1)
  xpos, xquat = [pos0[..., 0, :]], [quat0[..., 0, :]]
  xaxis = [pos0[..., 0, :]] * topo.njnt
  xanchor = [pos0[..., 0, :]] * topo.njnt
  for b in range(1, topo.nbody):
    if b == topo.free_body:
      pos, quat = _free_pose(topo, qpos)
    else:
      par = topo.body_parentid[b]
      pos = xpos[par] + sp.quat_rotate(xquat[par], p.body_pos[..., b, :])
      quat = sp.quat_mul(xquat[par], p.body_quat[..., b, :])
      for j in topo.body_jnts[b]:
        axis = p.jnt_axis[..., j, :]
        jpos = p.jnt_pos[..., j, :]
        xaxis[j] = sp.quat_rotate(quat, axis)
        xanchor[j] = sp.quat_rotate(quat, jpos) + pos
        a = topo.jnt_qposadr[j]
        angle = qpos[..., a] - p.qpos0[..., a]
        if topo.dof_kind[topo.jnt_dofadr[j]] == DOF_HINGE:
          quat = sp.quat_mul(quat, sp.axis_angle_quat(axis, angle))
          pos = xanchor[j] - sp.quat_rotate(quat, jpos)
        else:
          pos = pos + xaxis[j] * angle.unsqueeze(-1)
    xpos.append(pos)
    xquat.append(quat)
  return (
    torch.stack(xpos, -2),
    torch.stack(xquat, -2),
    torch.stack(xaxis, -2),
    torch.stack(xanchor, -2),
  )

def _dof_motion(topo, xpos, xquat, xaxis, xanchor) -> Tensor:
  """S_d for all dofs, [..., nv, 6]. Free dofs are 0..5 (checked in Topology)."""
  parts = []
  if topo.free_body is not None:
    pos = xpos[..., topo.free_body, :]
    rot = sp.quat_to_mat(xquat[..., topo.free_body, :])
    eye = torch.eye(3, dtype=pos.dtype, device=pos.device).expand(*pos.shape[:-1], 3, 3)
    w = rot.transpose(-1, -2)  # rows = body axes in world
    trans = torch.cat([torch.zeros_like(eye), eye], -1)
    rotm = torch.cat([w, -sp.cross(w, pos.unsqueeze(-2))], -1)
    parts += [trans, rotm]
  nfree = 6 if topo.free_body is not None else 0
  if topo.nv > nfree:
    jnt = topo.dof_jnt[nfree:]
    hinge = topo.dof_hinge[nfree:].unsqueeze(-1)
    ax = xaxis[..., jnt, :]
    an = xanchor[..., jnt, :]
    w = ax * hinge
    v = -sp.cross(ax, an) * hinge + ax * (1.0 - hinge)
    parts.append(torch.cat([w, v], -1))
  return torch.cat(parts, -2)

def mass_matrix(topo: Topology, kin: Kinematics, p: BodyParams) -> Tensor:
  """Joint-space inertia M(q) [..., nv, nv], as `mj_fullM` (armature included).

  CRBA in masked form: composite inertias I^c_b = Σ_{c in subtree(b)} I_c, then
  M[d, e] = S_dᵀ I^c_{body(e)} S_e for d an ancestor-or-self of e.
  """
  s = kin.dof_motion
  topo = topo.like(s)
  comp = sp.tree_mix(topo.subtree_mask, kin.sinert.flatten(-2)).unflatten(-1, (6, 6))
  f = sp.mv(comp[..., topo.dof_body, :, :], s)  # [..., nv, 6]
  g = sp.mm(s, f.transpose(-1, -2))  # [d, e] = S_d · I^c_{body(e)} S_e
  up = g * topo.dof_chain.transpose(0, 1)
  m = up + up.transpose(-1, -2) - torch.diag_embed(torch.diagonal(up, dim1=-2, dim2=-1))
  return m + torch.diag_embed(p.dof_armature.expand(*m.shape[:-1]))

def body_velocities(kin: Kinematics, qvel: Tensor) -> Tensor:
  """Spatial velocity of every body, [..., nbody, 6]."""
  return sp.tree_mix(kin.mask, kin.dof_motion * qvel.unsqueeze(-1))

def rnea(
  topo: Topology,
  kin: Kinematics,
  p: BodyParams,
  qvel: Tensor,
  qacc: Tensor | None = None,
  gravity: bool = True,
) -> Tensor:
  """Inverse dynamics without armature: M_rb q̈ + C q̇ + g, [..., nv].

  With qacc=None this is `qfrc_bias`. Armature is not included (MuJoCo adds it in M
  only), so `rnea(qacc) + armature * qacc == M @ qacc + qfrc_bias`.
  """
  s = kin.dof_motion
  topo = topo.like(s)

  # Velocity of the frame each dof axis is fixed in: the chain up to and including
  # the dof (hinge/slide, free translation), or the whole body (free rotation).
  sq = s * qvel.unsqueeze(-1)
  vel = sp.tree_mix(kin.mask, sq)
  v_chain = sp.tree_mix(topo.dof_chain, sq)
  free_rot = topo.dof_free_rot.unsqueeze(-1)
  v_frame = free_rot * vel[..., topo.dof_body, :] + (1.0 - free_rot) * v_chain
  s_dot = sp.cross_motion(v_frame, s)  # [..., nv, 6]

  acc_d = s_dot * qvel.unsqueeze(-1)
  if qacc is not None:
    acc_d = acc_d + s * qacc.unsqueeze(-1)
  acc = sp.tree_mix(kin.mask, acc_d)
  if gravity:
    g = p.gravity.expand(*acc.shape[:-2], 3)
    acc = acc + torch.cat([torch.zeros_like(g), -g], -1).unsqueeze(-2)
  inert = kin.sinert
  f = sp.mv(inert, acc) + sp.cross_force(vel, sp.mv(inert, vel))
  # τ_d = S_d · Σ_{b: d moves b} f_b
  return (s * sp.tree_mix(kin.mask.transpose(0, 1), f)).sum(-1)

def gravity_forces(topo: Topology, kin: Kinematics, p: BodyParams) -> Tensor:
  """g(q) [..., nv]: generalized gravity force (what qfrc_bias holds at q̇ = 0)."""
  zero = kin.dof_motion.new_zeros(kin.dof_motion.shape[:-1])
  return rnea(topo, kin, p, zero)

def jacobian(kin: Kinematics, body: Tensor | int, point: Tensor) -> tuple[Tensor, Tensor]:
  """Jacobians of world points rigidly attached to bodies, as `mj_jac`.

  body: int or long [F]; point: [..., F, 3] (or [..., 3] for an int body), world.
  Returns jacp, jacr: [..., F, 3, nv].
  """
  single = isinstance(body, int)
  if single:
    body = torch.tensor([body], device=point.device)
    point = point.unsqueeze(-2)
  mask = kin.mask[body]  # [F, nv]
  s = kin.dof_motion.unsqueeze(-3)  # [..., 1, nv, 6]
  w, v = s[..., :3], s[..., 3:]
  lin = v + sp.cross(w, point.unsqueeze(-2))
  jacp = (lin * mask[..., None]).transpose(-1, -2)
  jacr = (w * mask[..., None]).transpose(-1, -2).expand_as(jacp)
  if single:
    return jacp.squeeze(-3), jacr.squeeze(-3)
  return jacp, jacr

def subtree_com(topo: Topology, kin: Kinematics, body: int) -> tuple[Tensor, Tensor]:
  """Subtree centre of mass [..., 3] and its Jacobian [..., 3, nv]
  (`mj_jacSubtreeCom`)."""
  ids = list(topo.subtree(body))
  m = kin.mass[..., ids]
  total = m.sum(-1, keepdim=True)
  com = (m.unsqueeze(-1) * kin.xipos[..., ids, :]).sum(-2) / total
  jacp, _ = jacobian(kin, torch.tensor(ids, device=m.device), kin.xipos[..., ids, :])
  jac = (m[..., None, None] * jacp).sum(-3) / total.unsqueeze(-1)
  return com, jac

def composite_inertia(topo: Topology, kin: Kinematics, bodies: list[int]) -> Tensor:
  """6×6 spatial inertia [..., 6, 6] (at the world origin, world-aligned) of the union
  of the subtrees rooted at `bodies` — the CRB inertia of those subtrees."""
  ids = sorted({b for r in bodies for b in topo.subtree(r)})
  i_b = sp.spatial_inertia(
    kin.mass[..., ids], kin.xipos[..., ids, :], kin.cinert[..., ids, :, :]
  )
  return i_b.sum(-3)

def integrate_qpos(topo: Topology, qpos: Tensor, qvel: Tensor, dt: float) -> Tensor:
  """q ⊕ dt·v as `mj_integratePos`: quaternion exponential for the free joint (body-
  frame angular velocity), Euler for the rest."""
  topo = topo.like(qpos)
  out = qpos.clone()
  out[..., topo.act_qadr] = qpos[..., topo.act_qadr] + dt * qvel[..., topo.act_dadr]
  if topo.free_body is not None:
    j = topo.body_jnts[topo.free_body][0]
    a, d = topo.jnt_qposadr[j], topo.jnt_dofadr[j]
    out[..., a : a + 3] = qpos[..., a : a + 3] + dt * qvel[..., d : d + 3]
    w = qvel[..., d + 3 : d + 6]
    angle = w.norm(dim=-1)
    axis = w / angle.clamp_min(1e-12).unsqueeze(-1)
    dq = sp.axis_angle_quat(axis, angle * dt)
    out[..., a + 3 : a + 7] = sp.quat_normalize(sp.quat_mul(qpos[..., a + 3 : a + 7], dq))
  return out
