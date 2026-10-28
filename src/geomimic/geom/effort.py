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
from geomimic.geom.operational import chol_solve, contact_projector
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
  V3, τᵀ M̄_c⁻¹ τ.
  """
  if jc is None:
    low = torch.linalg.cholesky_ex(m).L
    y = torch.linalg.solve_triangular(low, tau_dof.unsqueeze(-1), upper=False)
    return y.squeeze(-1).square().sum(-1)
  proj = contact_projector(m, jc, mask)
  return (tau_dof.unsqueeze(-2) @ proj.minv_c @ tau_dof.unsqueeze(-1))[..., 0, 0]


def normalized_effort(d_act: Tensor, p: BodyParams) -> Tensor:
  """D_act / (m g²): dimensionless."""
  return d_act / (p.total_mass * p.gravity.square().sum(-1))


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
