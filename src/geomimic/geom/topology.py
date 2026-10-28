"""Static kinematic tree of a compiled MuJoCo model (one per template).

Everything here is shared by all worlds of a template: MuJoCo Warp batches model
*fields* per world but the tree is fixed per compiled model (brief §1, MJWarp facts).
Per-world numbers live in `geomimic.bodies.params.BodyParams`.

Supported joints: one free joint on a child of the world body, hinges and slides
(several per body allowed). Ball joints raise.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from torch import Tensor

# Per-dof motion kinds.
DOF_LINEAR = 0  # slide joint or free-joint translation
DOF_HINGE = 1
DOF_FREE_ROT = 2  # free-joint rotation: axes fixed in the body, qvel in body frame


@dataclass(frozen=True)
class Level:
  """Bodies at one tree depth (free body excluded), for depth-batched FK. Bodies
  without a joint are treated as hinges with angle 0."""

  bodies: Tensor  # [L] long
  parent_slot: Tensor  # [L] long: parent's index in the FK concatenation order
  jnt: Tensor  # [L] long, 0 where the body has no joint
  qadr: Tensor  # [L] long, 0 where the body has no joint
  has_jnt: Tensor  # [L] float
  slide: Tensor  # [L] float


@dataclass(frozen=True)
class Topology:
  nbody: int
  nq: int
  nv: int
  njnt: int
  body_parentid: tuple[int, ...]
  body_jnts: tuple[tuple[int, ...], ...]  # joints of each body, in MuJoCo order
  jnt_type: tuple[int, ...]
  jnt_qposadr: tuple[int, ...]
  jnt_dofadr: tuple[int, ...]
  dof_bodyid: tuple[int, ...]
  dof_kind: tuple[int, ...]
  free_body: int | None  # body carrying the free joint, if any
  body_dof_mask: Tensor  # [nbody, nv] float: dof moves the body (own or ancestor)
  dof_chain: Tensor  # [nv, nv] float: d' is d or an ancestor dof of d
  actuated_dofs: tuple[int, ...]  # hinge/slide dofs (everything but the free joint)
  actuated_qpos: tuple[int, ...]  # their qpos addresses
  body_names: tuple[str, ...]
  jnt_names: tuple[str, ...]
  subtree_mask: Tensor  # [nbody, nbody] float: [c, b] = b is in the subtree of c
  dof_jnt: Tensor  # [nv] long: joint of each dof
  act_qadr: Tensor  # [nact] long: `actuated_qpos` as a tensor
  act_dadr: Tensor  # [nact] long: `actuated_dofs` as a tensor
  dof_body: Tensor  # [nv] long: body of each dof
  dof_hinge: Tensor  # [nv] float
  dof_free_rot: Tensor  # [nv] float
  levels: tuple[Level, ...] | None  # depth-batched FK plan; None if a body has >1 joint
  level_inv: Tensor | None  # [nbody] long: body -> index in the FK concatenation
  jnt_slot: Tensor | None  # [njnt] long: joint -> its body's index among level bodies

  @property
  def nact(self) -> int:
    return len(self.actuated_dofs)

  @property
  def base_dofs(self) -> tuple[int, ...]:
    return tuple(d for d in range(self.nv) if d not in set(self.actuated_dofs))

  def body_id(self, name: str) -> int:
    return self.body_names.index(name)

  def subtree(self, body: int) -> tuple[int, ...]:
    """Bodies in the subtree rooted at `body`, `body` included."""
    out = [body]
    for b in range(body + 1, self.nbody):
      if self.body_parentid[b] in out:
        out.append(b)
    return tuple(out)

  def to(self, device: torch.device | str, dtype: torch.dtype) -> Topology:
    return _replace_tensors(self, device, dtype)

  def like(self, x: Tensor) -> Topology:
    """This topology with tensors on x's device and dtype (no copy if they match;
    move it once with `to` for the hot path)."""
    m = self.body_dof_mask
    if m.dtype == x.dtype and m.device == x.device:
      return self
    return self.to(x.device, x.dtype)

  @classmethod
  def from_mjmodel(cls, m: mujoco.MjModel) -> Topology:
    jtypes = m.jnt_type.tolist()
    if mujoco.mjtJoint.mjJNT_BALL in jtypes:
      raise NotImplementedError("ball joints are not supported")
    body_jnts = tuple(
      tuple(range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))
      if m.body_jntnum[b] > 0
      else ()
      for b in range(m.nbody)
    )
    free_body = None
    dof_kind = np.empty(m.nv, dtype=np.int64)
    for j, t in enumerate(jtypes):
      d = m.jnt_dofadr[j]
      b = m.jnt_bodyid[j]
      if t == mujoco.mjtJoint.mjJNT_FREE:
        if len(body_jnts[b]) != 1 or m.body_parentid[b] != 0:
          raise NotImplementedError("free joint must be alone on a child of world")
        free_body = int(b)
        dof_kind[d : d + 3] = DOF_LINEAR
        dof_kind[d + 3 : d + 6] = DOF_FREE_ROT
      elif t == mujoco.mjtJoint.mjJNT_HINGE:
        dof_kind[d] = DOF_HINGE
      else:
        dof_kind[d] = DOF_LINEAR

    mask = np.zeros((m.nbody, m.nv))
    for b in range(1, m.nbody):
      a = b
      while a > 0:
        for j in body_jnts[a]:
          nd = 6 if jtypes[j] == mujoco.mjtJoint.mjJNT_FREE else 1
          mask[b, m.jnt_dofadr[j] : m.jnt_dofadr[j] + nd] = 1.0
        a = m.body_parentid[a]
    chain = np.zeros((m.nv, m.nv))
    for d in range(m.nv):
      a = d
      while a >= 0:
        chain[d, a] = 1.0
        a = m.dof_parentid[a]

    act_jnts = [j for j, t in enumerate(jtypes) if t != mujoco.mjtJoint.mjJNT_FREE]
    if free_body is not None and m.jnt_dofadr[body_jnts[free_body][0]] != 0:
      raise NotImplementedError("the free joint must own dofs 0..5")
    sub = np.zeros((m.nbody, m.nbody))
    for b in range(m.nbody):
      a = b
      while True:
        sub[a, b] = 1.0
        if a == 0:
          break
        a = m.body_parentid[a]
    depth = [0] * m.nbody
    for b in range(1, m.nbody):
      depth[b] = depth[m.body_parentid[b]] + 1
    levels = level_inv = jnt_slot = None
    if all(len(body_jnts[b]) <= 1 for b in range(1, m.nbody)):
      levels = []
      order = [0] + ([free_body] if free_body is not None else [])
      lvl_bodies: list[int] = []
      for lv in range(1, max(depth) + 1):
        bodies = [b for b in range(1, m.nbody) if depth[b] == lv and b != free_body]
        if not bodies:
          continue
        jnt = [body_jnts[b][0] if body_jnts[b] else -1 for b in bodies]

        def lt(x):
          return torch.as_tensor(x, dtype=torch.long)

        parent_slot = [order.index(m.body_parentid[b]) for b in bodies]
        order += bodies
        lvl_bodies += bodies
        levels.append(
          Level(
            bodies=lt(bodies),
            parent_slot=lt(parent_slot),
            jnt=lt([max(j, 0) for j in jnt]),
            qadr=lt([m.jnt_qposadr[j] if j >= 0 else 0 for j in jnt]),
            has_jnt=torch.tensor([float(j >= 0) for j in jnt]),
            slide=torch.tensor(
              [float(j >= 0 and jtypes[j] == mujoco.mjtJoint.mjJNT_SLIDE) for j in jnt]
            ),
          )
        )
      levels = tuple(levels)
      level_inv = torch.as_tensor([order.index(b) for b in range(m.nbody)])
      jnt_slot = torch.as_tensor(
        [
          lvl_bodies.index(m.jnt_bodyid[j]) if m.jnt_bodyid[j] in lvl_bodies else 0
          for j in range(m.njnt)
        ]
      )
    return cls(
      nbody=m.nbody,
      nq=m.nq,
      nv=m.nv,
      njnt=m.njnt,
      body_parentid=tuple(m.body_parentid.tolist()),
      body_jnts=body_jnts,
      jnt_type=tuple(jtypes),
      jnt_qposadr=tuple(m.jnt_qposadr.tolist()),
      jnt_dofadr=tuple(m.jnt_dofadr.tolist()),
      dof_bodyid=tuple(m.dof_bodyid.tolist()),
      dof_kind=tuple(dof_kind.tolist()),
      free_body=free_body,
      body_dof_mask=torch.as_tensor(mask),
      dof_chain=torch.as_tensor(chain),
      actuated_dofs=tuple(int(m.jnt_dofadr[j]) for j in act_jnts),
      actuated_qpos=tuple(int(m.jnt_qposadr[j]) for j in act_jnts),
      body_names=tuple(m.body(b).name for b in range(m.nbody)),
      jnt_names=tuple(m.joint(j).name for j in range(m.njnt)),
      subtree_mask=torch.as_tensor(sub),
      dof_jnt=torch.as_tensor(m.dof_jntid, dtype=torch.long),
      act_qadr=torch.as_tensor([int(m.jnt_qposadr[j]) for j in act_jnts], dtype=torch.long),
      act_dadr=torch.as_tensor([int(m.jnt_dofadr[j]) for j in act_jnts], dtype=torch.long),
      dof_body=torch.as_tensor(m.dof_bodyid, dtype=torch.long),
      dof_hinge=torch.as_tensor((dof_kind == DOF_HINGE).astype(np.float64)),
      dof_free_rot=torch.as_tensor((dof_kind == DOF_FREE_ROT).astype(np.float64)),
      levels=levels,
      level_inv=level_inv,
      jnt_slot=jnt_slot,
    )


def _replace_tensors(topo: Topology, device, dtype) -> Topology:
  from dataclasses import fields, replace

  def mv(t: Tensor) -> Tensor:
    return t.to(device=device, dtype=dtype if t.is_floating_point() else t.dtype)

  levels = None
  if topo.levels is not None:
    levels = tuple(
      Level(**{f.name: mv(getattr(lv, f.name)) for f in fields(Level)})
      for lv in topo.levels
    )
  return replace(
    topo,
    body_dof_mask=mv(topo.body_dof_mask),
    dof_chain=mv(topo.dof_chain),
    subtree_mask=mv(topo.subtree_mask),
    dof_jnt=mv(topo.dof_jnt),
    act_qadr=mv(topo.act_qadr),
    act_dadr=mv(topo.act_dadr),
    dof_body=mv(topo.dof_body),
    dof_hinge=mv(topo.dof_hinge),
    dof_free_rot=mv(topo.dof_free_rot),
    levels=levels,
    level_inv=None if topo.level_inv is None else mv(topo.level_inv),
    jnt_slot=None if topo.jnt_slot is None else mv(topo.jnt_slot),
  )
