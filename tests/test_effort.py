"""Projector, effort, invariance, free flight and parameter round-trip tests
(brief §3.2)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

from geomimic.bodies.params import BodyParams
from geomimic.geom import dynamics as dyn
from geomimic.geom.descriptor import DescriptorNormalizer, DescriptorSpec, descriptor
from geomimic.geom.effort import (
  actuated_to_dof,
  effort,
  forward_dynamics,
  geo_reward,
  pd_torque,
)
from geomimic.geom.operational import contact_projector, lambda_os
from geomimic.geom.topology import Topology

from models import SYNTHETIC_XML, random_state, synthetic_model

torch.set_default_dtype(torch.float64)


def _t(x):
  return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def _setup(xml: str = SYNTHETIC_XML):
  m = mujoco.MjModel.from_xml_string(xml)
  topo = Topology.from_mjmodel(m)
  p = BodyParams.from_mjmodel(m, topo, kp=80.0, kd=2.0, tau_max=60.0)
  return m, topo, p


def _states(m, n, seed=0):
  rng = np.random.default_rng(seed)
  qs, vs = zip(*[random_state(m, rng)[:2] for _ in range(n)])
  return _t(np.stack(qs)), _t(np.stack(vs))


def _foot_jac(topo, kin, name):
  b = topo.body_id(name)
  jacp, jacr = dyn.jacobian(kin, b, kin.xpos[..., b, :])
  return torch.cat([jacp, jacr], -2)


def test_projector_algebra():
  m, topo, p = _setup()
  q, _ = _states(m, 20)
  kin = dyn.fk(topo, p, q)
  M = dyn.mass_matrix(topo, kin, p)
  jc = torch.cat([_foot_jac(topo, kin, "l_foot"), _foot_jac(topo, kin, "r_foot")], -2)
  cp = contact_projector(M, jc, reg=0.0)
  assert (jc @ cp.minv_c).abs().max() < 1e-9
  assert (cp.minv_c @ M @ cp.minv_c - cp.minv_c).abs().max() < 1e-9
  assert (jc @ cp.proj).abs().max() < 1e-9
  # A row mask equals dropping the rows.
  mask = torch.zeros(12)
  mask[:6] = 1
  left = contact_projector(M, jc[..., :6, :], reg=0.0).minv_c
  assert (contact_projector(M, jc, mask, reg=0.0).minv_c - left).abs().max() < 1e-9


def test_projector_vs_mujoco_weld():
  xml = SYNTHETIC_XML.replace(
    "</worldbody>",
    '</worldbody><equality><weld body1="l_foot" solimp="0.99999 0.99999 0.0001"'
    ' solref="0.0002 1"/></equality>',
  )
  m, topo, p = _setup(xml)
  m.opt.timestep = 1e-4
  d = mujoco.MjData(m)
  rng = np.random.default_rng(1)
  f = rng.normal(scale=20.0, size=m.nv)
  d.qfrc_applied[:] = f
  mujoco.mj_forward(m, d)
  q = _t(d.qpos)
  kin = dyn.fk(topo, p, q)
  M = dyn.mass_matrix(topo, kin, p)
  g = dyn.gravity_forces(topo, kin, p)
  jc = _foot_jac(topo, kin, "l_foot")
  cp = contact_projector(M, jc, reg=0.0)
  passive = _t(d.qfrc_passive)
  qacc = cp.minv_c @ (_t(f) - g + passive)
  err = (qacc - _t(d.qacc)).abs().max() / _t(d.qacc).abs().max()
  assert err < 2e-3, float(err)


def test_lambda_floor():
  m, topo, p = _setup()
  q = _t(m.qpos0)[None]
  kin = dyn.fk(topo, p, q)  # straight legs: singular hand/foot directions
  M = dyn.mass_matrix(topo, kin, p)
  jp, jr = dyn.jacobian(kin, topo.body_id("l_hand"), kin.xpos[..., topo.body_id("l_hand"), :])
  os = lambda_os(M, torch.cat([jp, jr], -2), floor=1e-3)
  assert torch.isfinite(os.lam).all()
  ev = torch.linalg.eigvalsh(os.lam)
  assert (ev > 0).all()
  assert (ev.max() / ev.min() <= 1e3 * (1 + 1e-6)).all()
  assert torch.isfinite(os.log_cholesky()).all()


def _swap_legs(xml: str) -> str:
  a0 = xml.index('<body name="l_thigh"')
  b0 = xml.index('<body name="r_thigh"')
  t0 = xml.index('<body name="torso"')
  left, right = xml[a0:b0], xml[b0:t0]
  return xml[:a0] + right + left + xml[t0:]


def test_effort_invariance():
  """D_act (V2, V3), spec(M) and spec(Λ) do not depend on joint order, sign, offset."""
  m, topo, p = _setup()
  q, v = _states(m, 16, seed=3)
  rng = np.random.default_rng(4)
  tau_act = _t(rng.normal(scale=20.0, size=(16, topo.nact)))

  def quantities(topo, p, q, tau_act):
    kin = dyn.fk(topo, p, q)
    M = dyn.mass_matrix(topo, kin, p)
    tau = actuated_to_dof(topo, tau_act)
    jc = _foot_jac(topo, kin, "l_foot")
    lam = lambda_os(M, _foot_jac(topo, kin, "l_hand")).lam
    return (
      effort(M, tau),
      effort(M, tau, jc),
      torch.linalg.eigvalsh(M),
      torch.linalg.eigvalsh(lam),
    )

  ref = quantities(topo, p, q, tau_act)

  # Permutation (legs swapped in the tree) + sign flips + zero offsets.
  m2 = mujoco.MjModel.from_xml_string(_swap_legs(SYNTHETIC_XML))
  topo2 = Topology.from_mjmodel(m2)
  p2 = BodyParams.from_mjmodel(m2, topo2)
  flip = {"l_knee": -1.0, "r_hip_roll": -1.0, "waist_yaw": -1.0}
  offset = {"l_knee": 0.3, "waist_yaw": -0.7, "r_ankle": 0.2}
  q2 = torch.zeros(16, m2.nq)
  q2[:, :7] = q[:, :7]
  tau2 = torch.zeros(16, topo2.nact)
  for j2 in range(m2.njnt):
    name = topo2.jnt_names[j2]
    if not name:
      continue
    j1 = topo.jnt_names.index(name)
    a1, a2 = topo.jnt_qposadr[j1], topo2.jnt_qposadr[j2]
    s = flip.get(name, 1.0)
    p2.jnt_axis[j2] *= s
    p2.qpos0[a2] += offset.get(name, 0.0)
    q2[:, a2] = p2.qpos0[a2] + s * (q[:, a1] - p.qpos0[a1])
    tau2[:, topo2.actuated_qpos.index(a2)] = s * tau_act[:, topo.actuated_qpos.index(a1)]
  out = quantities(topo2, p2, q2, tau2)
  for a, b in zip(ref, out):
    assert torch.allclose(a, b, rtol=1e-8, atol=1e-10)


def test_pd_torque_and_reward_grad():
  m, topo, p = _setup()
  q, v = _states(m, 4)
  a = torch.randn(4, topo.nact, requires_grad=True)
  tau = pd_torque(topo, p, q, v, a)
  assert (tau.abs() <= p.tau_max + 1e-12).all()
  # unit action = kappa_a of the effort limit in proportional torque
  q_def = q.clone()
  q_def[:, list(topo.actuated_qpos)] = p.q_default
  t1 = pd_torque(topo, p, q_def, torch.zeros_like(v), torch.ones(1, topo.nact))
  assert torch.allclose(t1, 0.25 * p.tau_max.expand_as(t1))
  r = geo_reward(topo, p, q, v, a.tanh() * 0.1, weight=0.05)
  assert r.shape == (4,) and (r <= 0).all()
  r.sum().backward()
  assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
  small = torch.randn(2, topo.nact, requires_grad=True)
  assert torch.autograd.gradcheck(
    lambda x: geo_reward(topo, p, q[:2], v[:2], 0.01 * x, weight=1.0), (small,)
  )


def _rk4(topo, p, q, v, h, steps, tau=None):
  tau = torch.zeros_like(v) if tau is None else tau
  acc = lambda q_, v_: forward_dynamics(topo, p, q_, v_, tau)  # noqa: E731
  for _ in range(steps):
    k1v, k1a = v, acc(q, v)
    q2 = dyn.integrate_qpos(topo, q, k1v, h / 2)
    k2v = v + h / 2 * k1a
    k2a = acc(q2, k2v)
    q3 = dyn.integrate_qpos(topo, q, k2v, h / 2)
    k3v = v + h / 2 * k2a
    k3a = acc(q3, k3v)
    q4 = dyn.integrate_qpos(topo, q, k3v, h)
    k4v = v + h * k3a
    k4a = acc(q4, k4v)
    q = dyn.integrate_qpos(topo, q, (k1v + 2 * k2v + 2 * k3v + k4v) / 6, h)
    v = v + h * (k1a + 2 * k2a + 2 * k3a + k4a) / 6
  return q, v


def test_free_flight_vs_mujoco():
  m, topo, p = _setup()
  m.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
  m.opt.timestep = 2e-3
  m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_LIMIT
  steps = 300  # 0.6 s
  d = mujoco.MjData(m)
  rng = np.random.default_rng(5)
  qpos, qvel, _ = random_state(m, rng)
  d.qpos[:], d.qvel[:] = qpos, qvel
  mujoco.mj_step(m, d, nstep=steps)
  mujoco.mj_kinematics(m, d)
  q, _ = _rk4(topo, p, _t(qpos)[None], _t(qvel)[None], m.opt.timestep, steps)
  kin = dyn.fk(topo, p, q)
  err = (kin.xipos[0] - _t(d.xipos)).abs().max()
  assert err < 1e-4, float(err)


def test_kinetic_energy_conserved():
  m, topo, p = _setup()
  p.gravity.zero_()
  p.dof_damping.zero_()
  q, v = _states(m, 1, seed=6)
  def ke(q, v):
    M = dyn.mass_matrix(topo, dyn.fk(topo, p, q), p)
    return 0.5 * (v.unsqueeze(-2) @ M @ v.unsqueeze(-1))[..., 0, 0]
  e0 = ke(q, v)
  q1, v1 = _rk4(topo, p, q, v, 1e-3, 1000)
  assert ((ke(q1, v1) - e0).abs() / e0).max() < 1e-3


def test_params_roundtrip_mujoco():
  """Perturbed params written into a MjModel give the same M and bias as the layer
  computes from the params directly; a batch of worlds equals per-world calls."""
  m, topo, p = _setup()
  rng = np.random.default_rng(7)
  worlds = []
  for _ in range(4):
    w = p.map(torch.clone)
    w.body_mass *= _t(rng.uniform(0.6, 1.6, m.nbody))
    w.body_ipos += _t(rng.uniform(-0.02, 0.02, (m.nbody, 3)))
    w.body_pos[2:] *= _t(rng.uniform(0.7, 1.4, (m.nbody - 2, 1)))
    axis = w.jnt_axis + _t(rng.normal(scale=0.1, size=(m.njnt, 3)))
    w.jnt_axis = axis / axis.norm(dim=-1, keepdim=True)
    w.jnt_axis[0] = p.jnt_axis[0]
    worlds.append(w)
  batch = BodyParams.stack(worlds)
  q, v = _states(m, 4, seed=8)
  kin = dyn.fk(topo, batch, q)
  M = dyn.mass_matrix(topo, kin, batch)
  bias = dyn.rnea(topo, kin, batch, v)
  for i, w in enumerate(worlds):
    mw = synthetic_model()
    w.write_mjmodel(mw)
    d = mujoco.MjData(mw)
    d.qpos[:], d.qvel[:] = q[i].numpy(), v[i].numpy()
    mujoco.mj_forward(mw, d)
    full = np.zeros((mw.nv, mw.nv))
    mujoco.mj_fullM(mw, d, full)
    assert np.abs(M[i].numpy() - full).max() < 1e-9
    assert np.abs(bias[i].numpy() - d.qfrc_bias).max() < 1e-9


def _spec(topo, m):
  stand = _t(m.qpos0)
  crouch = stand.clone()
  for j, val in (("l_knee", 1.0), ("r_knee", 1.0), ("l_hip_pitch", -0.5)):
    crouch[topo.jnt_qposadr[topo.jnt_names.index(j)]] = val
  arms = stand.clone()
  arms[topo.jnt_qposadr[topo.jnt_names.index("l_shoulder")]] = -2.5
  names = ("pelvis", "l_foot", "r_foot", "l_hand", "r_arm")
  return DescriptorSpec(
    poses=torch.stack([stand, crouch, arms]),
    point_bodies=tuple(topo.body_id(n) for n in names),
    point_offsets=torch.zeros(5, 3),
    groups={
      "legs": (topo.body_id("l_thigh"), topo.body_id("r_thigh")),
      "arms": (topo.body_id("l_arm"), topo.body_id("r_arm")),
      "torso": (topo.body_id("torso"),),
    },
    slot_perm=tuple(range(topo.nact)) + (-1,) * (32 - topo.nact),
    imu_slot=0,
    imu_offset=torch.zeros(3),
  )


def test_descriptor_batch_and_normalizer():
  m, topo, p = _setup()
  spec = _spec(topo, m)
  rng = np.random.default_rng(9)
  bodies = []
  for _ in range(3):
    w = p.map(torch.clone)
    w.body_mass *= _t(rng.uniform(0.7, 1.4, m.nbody))
    bodies.append(w)
  batch = BodyParams.stack(bodies)
  d = descriptor(topo, batch, spec)
  assert d.ndim == 2 and torch.isfinite(d).all()
  for i, w in enumerate(bodies):
    assert torch.allclose(descriptor(topo, w, spec), d[i], atol=1e-9)
  norm = DescriptorNormalizer(d.shape[-1])
  norm.update(d)
  z = norm(d)
  const = (d - d[0]).abs().amax(0) < 1e-12
  assert (z[:, const] == 0).all()
  assert z[:, ~const].abs().max() < 3


def test_effort_v3_matches_projector():
  """The factorized V3 path equals τᵀ M̄_c⁻¹ τ from the explicit projector, masks too."""
  m, topo, p = _setup()
  q, _ = _states(m, 8, seed=11)
  kin = dyn.fk(topo, p, q)
  M = dyn.mass_matrix(topo, kin, p)
  jc = torch.cat([_foot_jac(topo, kin, "l_foot"), _foot_jac(topo, kin, "r_foot")], -2)
  tau = torch.randn(8, topo.nv)
  mask = torch.ones(8, 12)
  mask[::2, 6:] = 0
  mask[1::4] = 0
  ref = (tau.unsqueeze(-2) @ contact_projector(M, jc, mask).minv_c @ tau.unsqueeze(-1))
  assert torch.allclose(effort(M, tau, jc, mask), ref[..., 0, 0], rtol=1e-8)
