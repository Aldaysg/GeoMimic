"""PD actuator torque and the coordinate-free effort term D_act (proposal §3.5).

    D_act = (Sᵀτ)ᵀ M̄_c⁻¹ (Sᵀτ)       (V3, contact-projected)
    D_act = (Sᵀτ)ᵀ M⁻¹ (Sᵀτ)         (V2, unprojected)
    r_geo = −w · D_act / (m g²)       dimensionless, one w for every body

D_act is the squared norm of the acceleration the actuators produce, measured in the
kinetic-energy metric, so it does not depend on joint coordinates (order, sign,
zero offset) — `tests/test_effort.py` checks this. Always compute it from the PD
torque at a state (brief pitfall 4), never from second differences of predicted
states; `el_residual` is the finite-difference diagnostic only.
"""

from __future__ import annotations

import torch
from torch import Tensor

from geomimic.bodies.params import BodyParams
from geomimic.geom import dynamics as dyn
from geomimic.geom.operational import chol_solve
from geomimic.geom.topology import Topology


def pd_torque(
  topo: Topology, p: BodyParams, qpos: Tensor, qvel: Tensor, action: Tensor
) -> Tensor:
  """τ = clip(k_p (q_default + α a − q) − k_d q̇, ±τ_max), [..., nact]."""
  topo = topo.like(qpos)
  q = qpos[..., topo.act_qadr]
  qd = qvel[..., topo.act_dadr]
  q_sp = p.q_default + p.action_scale * action
  tau = p.kp * (q_sp - q) - p.kd * qd
  return torch.maximum(torch.minimum(tau, p.tau_max), -p.tau_max)


def actuated_to_dof(topo: Topology, tau: Tensor) -> Tensor:
  """Sᵀτ: actuated torques [..., nact] -> generalized forces [..., nv] (0 on base)."""
  out = tau.new_zeros(*tau.shape[:-1], topo.nv)
  return out.index_copy(-1, topo.like(tau).act_dadr, tau)


def effort(
  m: Tensor,
  tau_dof: Tensor,
  jc: Tensor | None = None,
  mask: Tensor | None = None,
) -> Tensor:
  """D_act [...] for generalized actuator forces tau_dof [..., nv].

  Without jc: V2, τᵀ M⁻¹ τ. With contact rows jc [..., r, n] (+ optional row mask):
  V3, τᵀ M̄_c⁻¹ τ = τᵀM⁻¹τ − uᵀ A⁻¹ u with u = Jc M⁻¹ τ, A = Jc M⁻¹ Jcᵀ, computed
  without forming M̄_c⁻¹ (same masking and regularization as `contact_projector`).
  """
  low = torch.linalg.cholesky_ex(m).L
  y = torch.linalg.solve_triangular(low, tau_dof.unsqueeze(-1), upper=False)
  d2 = y.squeeze(-1).square().sum(-1)
  if jc is None:
    return d2
  r = jc.shape[-2]
  if mask is None:
    mask = torch.ones(jc.shape[:-1], dtype=m.dtype, device=m.device)
  mask = mask.to(m.dtype)
  w = torch.linalg.solve_triangular(
    low, (jc * mask.unsqueeze(-1)).transpose(-1, -2), upper=False
  )  # L⁻¹ Jcᵀ [..., n, r]
  a = w.transpose(-1, -2) @ w
  u = (w.transpose(-1, -2) @ y).squeeze(-1)  # Jc M⁻¹ τ [..., r]
  scale = torch.diagonal(a, dim1=-2, dim2=-1).sum(-1) / mask.sum(-1).clamp_min(1.0)
  eye = torch.eye(r, dtype=m.dtype, device=m.device)
  a = a + torch.diag_embed(1.0 - mask) + _REG * scale[..., None, None] * eye
  la = torch.linalg.cholesky_ex(a).L
  z = torch.linalg.solve_triangular(la, u.unsqueeze(-1), upper=False)
  return d2 - z.squeeze(-1).square().sum(-1)


# Relative Tikhonov term on the contact block, as `contact_projector`'s default.
_REG = 1e-8


def normalized_effort(d_act: Tensor, p: BodyParams) -> Tensor:
  """D_act / (m g²): dimensionless."""
  return d_act / (p.total_mass * p.gravity.square().sum(-1))


def torque_sq(tau: Tensor, p: BodyParams) -> Tensor:
  """Baseline effort Σ τ² / (m g)² [...] over actuated torques [..., nact] (units m²)."""
  return tau.square().sum(-1) / (p.total_mass * p.gravity.norm(dim=-1)).square()


def abs_power(tau: Tensor, qd: Tensor, p: BodyParams) -> Tensor:
  """Baseline effort Σ |τ q̇| / (m g) [...] over actuated torques and joint velocities
  [..., nact] (units m/s)."""
  return (tau * qd).abs().sum(-1) / (p.total_mass * p.gravity.norm(dim=-1))


def geo_reward(
  topo: Topology,
  p: BodyParams,
  qpos: Tensor,
  qvel: Tensor,
  action: Tensor,
  weight: float,
  contact_jac: Tensor | None = None,
  contact_mask: Tensor | None = None,
) -> Tensor:
  """r_geo = −w D_act / (m g²) at a (predicted) state, through the PD torque."""
  kin = dyn.fk(topo, p, qpos)
  m = dyn.mass_matrix(topo, kin, p)
  tau = actuated_to_dof(topo, pd_torque(topo, p, qpos, qvel, action))
  return -weight * normalized_effort(effort(m, tau, contact_jac, contact_mask), p)


def el_residual(
  topo: Topology,
  p: BodyParams,
  qpos: Tensor,
  qvel: Tensor,
  qvel_next: Tensor,
  tau_dof: Tensor,
  dt: float,
) -> Tensor:
  """Diagnostic only: M (v' − v)/dt + C v + g − τ at (q, v), [..., nv].

  For logged or predicted transitions; the residual is the unexplained generalized
  force (contacts, model error). Do not train on it (finite-difference noise).
  """
  kin = dyn.fk(topo, p, qpos)
  m = dyn.mass_matrix(topo, kin, p)
  bias = dyn.rnea(topo, kin, p, qvel)
  acc = (qvel_next - qvel) / dt
  return (m @ acc.unsqueeze(-1)).squeeze(-1) + bias - tau_dof


def forward_dynamics(
  topo: Topology, p: BodyParams, qpos: Tensor, qvel: Tensor, tau_dof: Tensor
) -> Tensor:
  """Unconstrained q̈ = M⁻¹ (τ − C q̇ − g − damping q̇), [..., nv]."""
  kin = dyn.fk(topo, p, qpos)
  m = dyn.mass_matrix(topo, kin, p)
  rhs = tau_dof - dyn.rnea(topo, kin, p, qvel) - p.dof_damping * qvel
  return chol_solve(m, rhs.unsqueeze(-1)).squeeze(-1)
