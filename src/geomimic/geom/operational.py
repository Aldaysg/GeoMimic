"""Operational-space inertia, contact-consistent inverse inertia, reduced metrics.

Λ uses an eigenvalue *floor* on J M⁻¹ Jᵀ (brief §3.2, pitfall 7): straight knees and
elbows make it singular every step, and a floor keeps the well-conditioned directions
exact where uniform damping would bias all of them.

The contact projector works in full coordinates with a row mask (B2's advice): rows of
inactive contacts are replaced by identity rows, so a batch can mix contact modes
without reshaping and without singular blocks. Redundant active rows (four points on a
flat foot = 12 rows of rank 6) are handled by a small relative Tikhonov term.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from geomimic.geom.spatial import log_cholesky


def chol_solve(m: Tensor, b: Tensor) -> Tensor:
  """M⁻¹ b for SPD M [..., n, n], b [..., n, k].

  Cholesky + two triangular solves (cuBLAS trsm), not `torch.cholesky_solve`: the
  latter is ~15x slower batched under cuSOLVER, and MAGMA (the other backend) is not
  CUDA-graph safe."""
  low = torch.linalg.cholesky_ex(m).L
  y = torch.linalg.solve_triangular(low, b, upper=False)
  return torch.linalg.solve_triangular(low.transpose(-1, -2), y, upper=True)


@dataclass
class OperationalInertia:
  lam: Tensor  # [..., k, k] Λ = (J M⁻¹ Jᵀ)⁻¹ with eigenvalue floor
  jbar: Tensor  # [..., n, k] dynamically consistent inverse M⁻¹ Jᵀ Λ
  null: Tensor  # [..., n, n] Nᵀ = I − Jᵀ J̄ᵀ (torque null-space projector)
  floored: Tensor  # [...] fraction of eigenvalues raised to the floor

  def log_cholesky(self) -> Tensor:
    return log_cholesky(self.lam)


def lambda_os(m: Tensor, jac: Tensor, floor: float = 1e-3) -> OperationalInertia:
  """Operational-space inertia of task Jacobian jac [..., k, n].

  Eigenvalues of A = J M⁻¹ Jᵀ below `floor * max eig` are raised to that value.
  """
  minv_jt = chol_solve(m, jac.transpose(-1, -2))  # [..., n, k]
  a = jac @ minv_jt
  a = 0.5 * (a + a.transpose(-1, -2))
  evals, evecs = torch.linalg.eigh(a)
  lo = floor * evals[..., -1:].clamp_min(1e-30)
  clamped = torch.maximum(evals, lo)
  lam = (evecs / clamped.unsqueeze(-2)) @ evecs.transpose(-1, -2)
  jbar = minv_jt @ lam
  eye = torch.eye(m.shape[-1], dtype=m.dtype, device=m.device)
  null = eye - jac.transpose(-1, -2) @ jbar.transpose(-1, -2)
  floored = (evals < lo).to(m.dtype).mean(-1)
  return OperationalInertia(lam=lam, jbar=jbar, null=null, floored=floored)


@dataclass
class ContactProjection:
  minv: Tensor  # [..., n, n] M⁻¹
  minv_c: Tensor  # [..., n, n] M̄_c⁻¹ = M⁻¹ − M⁻¹Jcᵀ(Jc M⁻¹ Jcᵀ)⁻¹ Jc M⁻¹
  proj: Tensor  # [..., n, n] P_c = I − M⁻¹Jcᵀ(Jc M⁻¹ Jcᵀ)⁻¹ Jc (velocities onto ker Jc)


def contact_projector(
  m: Tensor, jc: Tensor, mask: Tensor | None = None, reg: float = 1e-8
) -> ContactProjection:
  """Contact-consistent inverse inertia for contact rows jc [..., r, n].

  mask [..., r] (bool or 0/1) selects active rows; inactive rows contribute nothing.
  `reg` is relative to the mean diagonal of the active block.
  """
  n = m.shape[-1]
  r = jc.shape[-2]
  eye_n = torch.eye(n, dtype=m.dtype, device=m.device)
  if mask is None:
    mask = torch.ones(jc.shape[:-1], dtype=m.dtype, device=m.device)
  mask = mask.to(m.dtype)
  jm = jc * mask.unsqueeze(-1)
  minv = chol_solve(m, eye_n.expand_as(m))
  minv = 0.5 * (minv + minv.transpose(-1, -2))
  minv_jt = minv @ jm.transpose(-1, -2)  # [..., n, r]
  a = jm @ minv_jt
  scale = torch.diagonal(a, dim1=-2, dim2=-1).sum(-1) / mask.sum(-1).clamp_min(1.0)
  eye_r = torch.eye(r, dtype=m.dtype, device=m.device)
  # Active block regularized; inactive rows/cols become identity.
  a = a + torch.diag_embed(1.0 - mask) + reg * scale[..., None, None] * eye_r
  k = chol_solve(a, minv_jt.transpose(-1, -2))  # (Jc M⁻¹ Jcᵀ)⁻¹ Jc M⁻¹ : [..., r, n]
  minv_c = minv - minv_jt @ k
  minv_c = 0.5 * (minv_c + minv_c.transpose(-1, -2))
  proj = eye_n - minv_jt @ chol_solve(a, jm)
  return ContactProjection(minv=minv, minv_c=minv_c, proj=proj)


def reduced_shape_metric(m: Tensor, nbase: int = 6) -> Tensor:
  """Locked inertia reduction for flight: M_ss − M_sb M_bb⁻¹ M_bs over the joint dofs
  (base = the first `nbase` dofs, MuJoCo's free joint)."""
  mbb = m[..., :nbase, :nbase]
  mbs = m[..., :nbase, nbase:]
  mss = m[..., nbase:, nbase:]
  return mss - mbs.transpose(-1, -2) @ chol_solve(mbb, mbs)
