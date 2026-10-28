"""Per-world body parameters: the one source of truth for simulator and geometry layer.

Fields use MuJoCo's names and representation (principal inertia + `body_iquat`, quats
(w, x, y, z)), so writing them into MuJoCo / MuJoCo Warp model fields is a copy and the
geometry layer reads exactly what the simulator integrates (brief §3.1, pitfall 3).
Every tensor has leading batch dims (worlds); the trailing dims are the model's.

Actuator fields are per actuated dof (`Topology.actuated_dofs` order, i.e. native
joint order): position-servo gains, effort limit, default pose and action scale, with
`q_sp = q_default + action_scale * a` (MorphMimic eq. 3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import mujoco
import numpy as np
import torch
from torch import Tensor

from geomimic.geom.topology import Topology

# BodyParams field -> MuJoCo model field, for the fields that exist in MjModel.
MJ_FIELDS = {
  "body_pos": "body_pos",
  "body_quat": "body_quat",
  "body_ipos": "body_ipos",
  "body_iquat": "body_iquat",
  "body_mass": "body_mass",
  "body_inertia": "body_inertia",
  "jnt_pos": "jnt_pos",
  "jnt_axis": "jnt_axis",
  "dof_armature": "dof_armature",
  "dof_damping": "dof_damping",
}


@dataclass
class BodyParams:
  body_pos: Tensor  # [..., nbody, 3]
  body_quat: Tensor  # [..., nbody, 4]
  body_ipos: Tensor  # [..., nbody, 3]
  body_iquat: Tensor  # [..., nbody, 4]
  body_mass: Tensor  # [..., nbody]
  body_inertia: Tensor  # [..., nbody, 3] principal moments
  jnt_pos: Tensor  # [..., njnt, 3]
  jnt_axis: Tensor  # [..., njnt, 3] unit
  qpos0: Tensor  # [..., nq] joint reference (MuJoCo's qpos0)
  dof_armature: Tensor  # [..., nv]
  dof_damping: Tensor  # [..., nv]
  gravity: Tensor  # [..., 3]
  kp: Tensor  # [..., nact]
  kd: Tensor  # [..., nact]
  tau_max: Tensor  # [..., nact]
  q_default: Tensor  # [..., nact]
  action_scale: Tensor  # [..., nact]

  @property
  def batch_shape(self) -> torch.Size:
    return self.body_mass.shape[:-1]

  @property
  def total_mass(self) -> Tensor:
    return self.body_mass.sum(-1)

  def map(self, fn) -> BodyParams:
    return replace(self, **{f.name: fn(getattr(self, f.name)) for f in fields(self)})

  def to(self, *args, **kwargs) -> BodyParams:
    return self.map(lambda t: t.to(*args, **kwargs))

  def expand(self, *batch: int) -> BodyParams:
    """Broadcast unbatched params to batch shape `batch`."""
    nb = len(self.batch_shape)
    return self.map(lambda t: t.expand(*batch, *t.shape[nb:]))

  def __getitem__(self, idx) -> BodyParams:
    return self.map(lambda t: t[idx])

  @classmethod
  def stack(cls, items: Sequence[BodyParams]) -> BodyParams:
    return cls(
      **{f.name: torch.stack([getattr(p, f.name) for p in items]) for f in fields(cls)}
    )

  @classmethod
  def from_mjmodel(
    cls,
    m: mujoco.MjModel,
    topo: Topology | None = None,
    *,
    kp: Sequence[float] | float = 100.0,
    kd: Sequence[float] | float = 2.0,
    tau_max: Sequence[float] | float = 100.0,
    q_default: Sequence[float] | None = None,
    action_scale: Sequence[float] | None = None,
    kappa_a: float = 0.25,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
  ) -> BodyParams:
    """Unbatched params of a compiled model plus actuator settings.

    MJCF files of mjlab robots carry no actuators (mjlab adds them from the entity
    config), so gains come in as arguments, per actuated dof or as one scalar.
    `action_scale` defaults to MorphMimic's `kappa_a * tau_max / kp`.
    `q_default` defaults to the actuated entries of `qpos0`.
    """
    topo = topo or Topology.from_mjmodel(m)

    def t(x) -> Tensor:
      return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

    def per_act(x) -> Tensor:
      return t(np.broadcast_to(np.asarray(x, dtype=np.float64), (topo.nact,)).copy())

    kp_t, kd_t, tau_t = per_act(kp), per_act(kd), per_act(tau_max)
    qd = (
      t(m.qpos0[list(topo.actuated_qpos)])
      if q_default is None
      else per_act(q_default)
    )
    scale = kappa_a * tau_t / kp_t if action_scale is None else per_act(action_scale)
    return cls(
      body_pos=t(m.body_pos),
      body_quat=t(m.body_quat),
      body_ipos=t(m.body_ipos),
      body_iquat=t(m.body_iquat),
      body_mass=t(m.body_mass),
      body_inertia=t(m.body_inertia),
      jnt_pos=t(m.jnt_pos),
      jnt_axis=t(m.jnt_axis),
      qpos0=t(m.qpos0),
      dof_armature=t(m.dof_armature),
      dof_damping=t(m.dof_damping),
      gravity=t(m.opt.gravity),
      kp=kp_t,
      kd=kd_t,
      tau_max=tau_t,
      q_default=qd,
      action_scale=scale,
    )

  def model_fields(self) -> dict[str, Tensor]:
    """MuJoCo field name -> tensor [..., *field shape], for per-world model fields.

    This is the payload for MuJoCo Warp's batched model fields (indexed by
    `worldid % field.shape[0]`); see `geomimic.sim.fields` for the writer.
    """
    return {mj: getattr(self, name) for name, mj in MJ_FIELDS.items()}

  def write_mjmodel(self, m: mujoco.MjModel) -> None:
    """Write an unbatched BodyParams into a CPU MjModel (tests, standalone checks).

    Writes the MJ_FIELDS and gravity. Derived fields MuJoCo computes at compile time
    (`body_subtreemass`, `dof_invweight0`, ...) are refreshed with `mj_setConst`.
    """
    if self.batch_shape:
      raise ValueError(f"expected unbatched params, got batch {tuple(self.batch_shape)}")
    for mj, val in self.model_fields().items():
      getattr(m, mj)[:] = val.detach().cpu().numpy()
    m.opt.gravity[:] = self.gravity.detach().cpu().numpy()
    mujoco.mj_setConst(m, mujoco.MjData(m))
