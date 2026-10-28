"""Computed morphology descriptor m_b (proposal §3.1), replacing MorphMimic's 9 hand
geometry features.

Blocks, in order (all at canonical poses with the base at the identity, so the world
frame is the pelvis frame):

  log_mass     [1]               log total mass
  log_eig_m    [P, max_dofs]     log eigenvalues of M at each pose, descending, padded
  crb          [G, 21]           log-Cholesky of each group's composite spatial inertia
                                 (legs, arms, torso, ...) at the stand pose
  lam          [P, K, 21]        log-Cholesky of the 6×6 Λ at each canonical point/pose
  points       [K, 3]            canonical point positions at the stand pose
  gains        [3, S]            log k_p, log k_d, log τ_max in canonical slot order,
                                 0 for absent slots
  imu          [n_imu + 3]       one-hot IMU slot + offset from its body origin

Everything is coordinate-free except the slot order of `gains`, which the canonical
map fixes. Normalize across the population with `DescriptorNormalizer`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from geomimic.bodies.params import BodyParams
from geomimic.geom import dynamics as dyn
from geomimic.geom import spatial as sp
from geomimic.geom.operational import lambda_os
from geomimic.geom.topology import Topology


@dataclass
class DescriptorSpec:
  poses: Tensor  # [P, nq] canonical poses (stand first); base qpos is overwritten
  point_bodies: tuple[int, ...]  # K canonical point bodies (pelvis, ankles, wrists)
  point_offsets: Tensor  # [K, 3] in each body's frame
  groups: dict[str, tuple[int, ...]]  # name -> subtree roots
  slot_perm: tuple[int, ...]  # S: actuated index of each canonical slot, -1 = absent
  imu_slot: int
  imu_offset: Tensor  # [3]
  n_imu_slots: int = 3
  max_dofs: int = 38  # 6 + 32 canonical slots
  lam_floor: float = 1e-3
  names: tuple[str, ...] = field(default=())


def _base_identity(topo: Topology, qpos: Tensor) -> Tensor:
  if topo.free_body is None:
    return qpos
  a = topo.jnt_qposadr[topo.body_jnts[topo.free_body][0]]
  out = qpos.clone()
  out[..., a : a + 7] = torch.tensor(
    [0, 0, 0, 1, 0, 0, 0], dtype=qpos.dtype, device=qpos.device
  )
  return out


def descriptor_blocks(topo: Topology, p: BodyParams, spec: DescriptorSpec) -> dict[str, Tensor]:
  """Descriptor blocks for params with batch shape [...] (see module docstring)."""
  batch = p.batch_shape
  dt, dev = p.body_mass.dtype, p.body_mass.device
  poses = _base_identity(topo, spec.poses.to(dtype=dt, device=dev))  # [P, nq]
  npose = poses.shape[0]
  pp = p.map(lambda t: t.unsqueeze(len(batch)))  # [..., 1, ...]: broadcast over poses
  kin = dyn.fk(topo, pp, poses)  # [..., P, ...]
  m = dyn.mass_matrix(topo, kin, pp)

  evals = torch.linalg.eigvalsh(m).flip(-1).clamp_min(1e-12).log()
  log_eig = torch.zeros(*batch, npose, spec.max_dofs, dtype=dt, device=dev)
  log_eig[..., : evals.shape[-1]] = evals

  bodies = torch.tensor(spec.point_bodies, device=dev)
  off = spec.point_offsets.to(dtype=dt, device=dev)
  pts = kin.xpos[..., bodies, :] + sp.quat_rotate(kin.xquat[..., bodies, :], off)
  jacp, jacr = dyn.jacobian(kin, bodies, pts)  # [..., P, K, 3, nv]
  jac6 = torch.cat([jacp, jacr], -2)
  lam = lambda_os(m.unsqueeze(-3), jac6, spec.lam_floor).log_cholesky()

  crb = torch.stack(
    [
      sp.log_cholesky(dyn.composite_inertia(topo, kin, list(roots))[..., 0, :, :])
      for roots in spec.groups.values()
    ],
    -2,
  )

  slots = torch.tensor(spec.slot_perm, device=dev)
  present = (slots >= 0).to(dt)
  idx = slots.clamp_min(0)
  gains = torch.stack(
    [p.kp[..., idx].log(), p.kd[..., idx].log(), p.tau_max[..., idx].log()], -2
  ) * present

  imu = torch.zeros(*batch, spec.n_imu_slots + 3, dtype=dt, device=dev)
  imu[..., spec.imu_slot] = 1.0
  imu[..., spec.n_imu_slots :] = spec.imu_offset.to(dtype=dt, device=dev)

  return {
    "log_mass": p.total_mass.log().unsqueeze(-1),
    "log_eig_m": log_eig,
    "crb": crb,
    "lam": lam,
    "points": pts[..., 0, :, :],
    "gains": gains,
    "imu": imu,
  }


def descriptor(topo: Topology, p: BodyParams, spec: DescriptorSpec) -> Tensor:
  """Flat raw descriptor [..., D]."""
  blocks = descriptor_blocks(topo, p, spec)
  nb = len(p.batch_shape)
  return torch.cat([b.flatten(nb) for b in blocks.values()], -1)


class DescriptorNormalizer:
  """Running mean/std over the body population; near-constant features map to 0
  (MorphMimic's rule, applied to population statistics — brief pitfall 9)."""

  def __init__(self, dim: int, eps: float = 1e-6, device=None, dtype=torch.float64):
    self.count = 0
    self.mean = torch.zeros(dim, device=device, dtype=dtype)
    self.m2 = torch.zeros(dim, device=device, dtype=dtype)
    self.eps = eps

  def update(self, x: Tensor) -> None:
    x = x.reshape(-1, x.shape[-1]).to(self.mean)
    n = x.shape[0]
    if n == 0:
      return
    mean_x = x.mean(0)
    m2_x = ((x - mean_x) ** 2).sum(0)
    tot = self.count + n
    delta = mean_x - self.mean
    self.mean = self.mean + delta * n / tot
    self.m2 = self.m2 + m2_x + delta**2 * self.count * n / tot
    self.count = tot

  @property
  def std(self) -> Tensor:
    return (self.m2 / max(self.count - 1, 1)).sqrt()

  def __call__(self, x: Tensor) -> Tensor:
    std = self.std.to(x)
    const = std <= self.eps * torch.maximum(torch.ones_like(std), self.mean.to(x).abs())
    out = (x - self.mean.to(x)) / torch.where(const, torch.ones_like(std), std)
    return torch.where(const, torch.zeros_like(out), out)
