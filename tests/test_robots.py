"""MorphMimic robot adapter and r_geo wrapper (needs the full environment)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("morphmimic")

from morphmimic.model.state import join_state, StateParts  # noqa: E402
from morphmimic.robots import get_robot  # noqa: E402

from geomimic.bodies.robots import (  # noqa: E402
  RobotGeometry,
  reference_contacts,
  sim_foot_contacts,
)
from geomimic.geom import dynamics as dyn  # noqa: E402
from geomimic.geom.effort import actuated_to_dof, pd_torque  # noqa: E402
from geomimic.train.geo_reward import GeoReward, GeoRewardCfg, install_geo_reward  # noqa: E402

from models import random_state  # noqa: E402

ROBOTS = ("g1", "x2", "t2")


@pytest.fixture(scope="module", params=ROBOTS)
def geom(request) -> RobotGeometry:
  return RobotGeometry.from_registry(request.param, dtype=torch.float64)


def test_mass_matrix_matches_entity_model(geom):
  """Includes the actuator armature mjlab adds (absent from the bare G1 MJCF)."""
  m = geom.model
  d = mujoco.MjData(m)
  rng = np.random.default_rng(0)
  for _ in range(5):
    q, _, _ = random_state(m, rng)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full)
    kin = dyn.fk(geom.topo, geom.params, torch.as_tensor(q))
    M = dyn.mass_matrix(geom.topo, kin, geom.params).numpy()
    assert np.abs(M - full).max() / np.abs(full).max() < 1e-9
  assert geom.params.dof_armature[6:].min() > 0


def test_pd_torque_matches_g1_actuators():
  """G1 uses MuJoCo position actuators: compare with actuator_force."""
  geom = RobotGeometry.from_registry("g1", dtype=torch.float64)
  m, topo, p = geom.model, geom.topo, geom.params
  d = mujoco.MjData(m)
  rng = np.random.default_rng(1)
  q, v, _ = random_state(m, rng)
  a = torch.as_tensor(rng.normal(scale=0.5, size=29))
  d.qpos[:], d.qvel[:] = q, v
  target = (p.q_default + p.action_scale * geom.action(a)).numpy()
  for i in range(m.nu):
    jnt = m.actuator_trnid[i, 0]
    d.ctrl[i] = target[topo.actuated_qpos.index(m.jnt_qposadr[jnt])]
  mujoco.mj_forward(m, d)
  tau = pd_torque(topo, p, torch.as_tensor(q), torch.as_tensor(v), geom.action(a))
  ours = np.zeros(m.nu)
  for i in range(m.nu):
    jnt = m.actuator_trnid[i, 0]
    ours[i] = tau[topo.actuated_qpos.index(m.jnt_qposadr[jnt])]
  assert np.abs(ours - d.actuator_force).max() < 1e-8


def test_canonical_roundtrip(geom):
  spec = get_robot(geom.name)
  qc = torch.randn(4, 29, dtype=torch.float64) * 0.3
  qpos = geom.qpos(qc)
  native = torch.zeros(4, spec.translator.num_native, dtype=torch.float64)
  native[:, geom.native_to_act] = qpos[:, geom.topo.act_qadr]
  assert torch.allclose(spec.translator.to_canonical(native), qc, atol=1e-12)


def test_effort_base_pose_invariant(geom):
  """D_act at the identity base equals D_act at random base poses (V2 and V3)."""
  rng = np.random.default_rng(2)
  qc = torch.randn(8, 29, dtype=torch.float64) * 0.3
  vc = torch.randn(8, 29, dtype=torch.float64)
  a = torch.randn(8, 29, dtype=torch.float64) * 0.5
  contact = torch.tensor([[1.0, 1.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]] * 2)
  ref = [geom.effort(qc, vc, a), geom.effort(qc, vc, a, contact)]
  base = geom.base_qpos.clone()
  quat = rng.normal(size=4)
  geom.base_qpos = torch.as_tensor(
    np.concatenate([rng.normal(size=3), quat / np.linalg.norm(quat)])
  )
  try:
    out = [geom.effort(qc, vc, a), geom.effort(qc, vc, a, contact)]
  finally:
    geom.base_qpos = base
  for r, o in zip(ref, out):
    assert torch.allclose(r, o, rtol=1e-9)
  assert (ref[1] <= ref[0] + 1e-9).all()  # projection removes constrained directions


def _standing_ref(geom: RobotGeometry, lift: float) -> torch.Tensor:
  """A 240-D reference state of the default pose, soles on the ground + lift."""
  spec = get_robot(geom.name)
  native = torch.zeros(1, spec.translator.num_native, dtype=torch.float64)
  native[:, geom.native_to_act] = geom.params.q_default
  qc = spec.translator.to_canonical(native)
  qpos = geom.qpos(qc)
  kin = dyn.fk(geom.topo, geom.params, qpos)
  ids = [geom.model.body(b).id for b in spec.tracked_bodies]
  pos = kin.xpos[:, ids].clone()
  pos[..., 2] -= (kin.xpos[:, geom.foot_bodies, 2] - geom.foot_sole).min() - lift
  zeros = torch.zeros_like(pos)
  return join_state(StateParts(qc, torch.zeros_like(qc), pos, kin.xquat[:, ids], zeros, zeros))


def test_reference_contacts(geom):
  assert reference_contacts(_standing_ref(geom, 0.0), geom.foot_sole).tolist() == [[1.0, 1.0]]
  assert reference_contacts(_standing_ref(geom, 0.2), geom.foot_sole).tolist() == [[0.0, 0.0]]


def test_geo_reward_wrapper(geom):
  ref = _standing_ref(geom, 0.0).expand(3, -1)
  state = ref.clone()
  state[:, :29] += 0.1 * torch.randn(3, 29, dtype=torch.float64)
  action = torch.randn(3, 29, dtype=torch.float64, requires_grad=True)

  class WM:
    def reward(self, next_state, ref, action, prev_action):
      return torch.ones(next_state.shape[0], dtype=next_state.dtype)

  wm = WM()
  geo = GeoReward(geom, GeoRewardCfg(weight=0.1, variant="v3"))
  install_geo_reward(wm, geo)
  r = wm.reward(state, ref, action, torch.zeros_like(action))
  assert (r < 1).all()
  r.sum().backward()
  assert torch.isfinite(action.grad).all() and action.grad.abs().sum() > 0
  wm0 = WM()
  install_geo_reward(wm0, GeoReward(geom, GeoRewardCfg(weight=0.0)))
  assert (wm0.reward(state, ref, action, action) == 1).all()


@pytest.mark.parametrize("variant", ["torque", "power"])
def test_baseline_penalties(geom, variant):
  """Torque and power baselines match their definitions on the PD torque, give
  gradients through the action, and `efforts_native` agrees with the canonical path."""
  ref = _standing_ref(geom, 0.0).expand(4, -1)
  state = ref.clone()
  state[:, :58] += 0.1 * torch.randn(4, 58, dtype=torch.float64)
  action = torch.randn(4, 29, dtype=torch.float64, requires_grad=True)
  qc, vc = state[:, :29], state[:, 29:58]
  q, v = geom.qpos(qc), geom.qvel(vc)
  tau = pd_torque(geom.topo, geom.params, q, v, geom.action(action))
  mg = geom.params.total_mass * 9.81
  qd = v[:, geom.topo.act_dadr]
  want = tau.square().sum(-1) / mg**2 if variant == "torque" else (tau * qd).abs().sum(-1) / mg
  got = geom.baseline_effort(qc, vc, action, variant)
  assert torch.allclose(got, want, rtol=1e-3)
  r = GeoReward(geom, GeoRewardCfg(weight=0.1, variant=variant))(state, ref, action)
  assert torch.allclose(r, -0.1 * 0.02 * got)
  r.sum().backward()
  assert torch.isfinite(action.grad).all() and action.grad.abs().sum() > 0

  n = get_robot(geom.name).translator.num_native
  qn = torch.randn(4, n, dtype=torch.float64) * 0.3
  vn = torch.randn(4, n, dtype=torch.float64)
  a = action.detach()
  e = geom.efforts_native(qn, vn, a)
  assert torch.allclose(e["d_act_norm"], geom.effort_native(qn, vn, a), rtol=1e-9)
  idx = geom.native_to_act
  qa = torch.cat([geom.base_qpos.expand(4, 7), qn[:, idx]], -1)
  tau = pd_torque(geom.topo, geom.params, qa, actuated_to_dof(geom.topo, vn[:, idx]), geom.action(a))
  assert torch.allclose(e["torque_sq"], tau.square().sum(-1) / mg**2, rtol=1e-6)
  assert torch.allclose(e["abs_power"], (tau * vn[:, idx]).abs().sum(-1) / mg, rtol=1e-6)


def test_efforts_native_v3(geom):
  """V3 with no foot in contact is V2; with feet in contact it is smaller."""
  n = get_robot(geom.name).translator.num_native
  qn = torch.randn(6, n, dtype=torch.float64) * 0.3
  vn = torch.randn(6, n, dtype=torch.float64)
  a = torch.randn(6, 29, dtype=torch.float64) * 0.5
  none = geom.efforts_native(qn, vn, a, torch.zeros(6, 2, dtype=torch.float64))
  assert torch.allclose(none["d_act_v3"], none["d_act_norm"], rtol=1e-6)
  both = geom.efforts_native(qn, vn, a, torch.ones(6, 2, dtype=torch.float64))
  assert (both["d_act_v3"] < both["d_act_norm"]).all()


def test_efforts_native_per_joint(geom):
  """Per-joint terms add up to the totals: Σ j_v2 = V2 D_act, Σ j_tau_sq = Σ τ²,
  pos + neg power = τ q̇ with |·| summing to Σ |τ q̇|; names follow the model order."""
  n = get_robot(geom.name).translator.num_native
  qn = torch.randn(5, n, dtype=torch.float64) * 0.3
  vn = torch.randn(5, n, dtype=torch.float64)
  a = torch.randn(5, 29, dtype=torch.float64) * 0.5
  e = geom.efforts_native(qn, vn, a, per_joint=True)
  m, g2 = geom.params.total_mass, 9.81
  assert torch.allclose(e["j_v2"].sum(-1) / (m * g2**2), e["d_act_norm"], rtol=1e-4)
  assert torch.allclose(e["j_tau_sq"].sum(-1) / (m * g2) ** 2, e["torque_sq"], rtol=1e-4)
  absp = (e["j_pos_power"] - e["j_neg_power"]).sum(-1) / (m * g2)
  assert torch.allclose(absp, e["abs_power"], rtol=1e-4)
  assert (e["j_pos_power"] >= 0).all() and (e["j_neg_power"] <= 0).all()
  names = geom.joint_names
  assert len(names) == e["j_v2"].shape[-1] == geom.topo.nact
  assert len(set(names)) == len(names)


def test_sim_foot_contacts():
  pos = torch.tensor([[[0.0, 0.0, 0.05], [0.0, 0.0, 0.20]]])
  vel = torch.tensor([[[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]])
  sole = torch.tensor([0.04, 0.04])
  assert sim_foot_contacts(pos, vel, sole).tolist() == [[1.0, 0.0]]
  assert sim_foot_contacts(pos, vel * 10, sole).tolist() == [[0.0, 0.0]]
