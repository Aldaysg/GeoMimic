"""Geometry layer vs MuJoCo (brief §3.2 tests, gate P0.3)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

from geomimic.bodies.params import BodyParams
from geomimic.geom import dynamics as dyn
from geomimic.geom.topology import Topology

from models import all_models, random_state

MODELS = all_models()
N_STATES = 50
RTOL64 = 1e-6


def _rel(a: np.ndarray, b: np.ndarray) -> float:
  return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-9))


def _mj_reference(m: mujoco.MjModel, n: int, seed: int = 0):
  """Batch of random states and MuJoCo's M, qfrc_bias, jacobians, xpos, xquat."""
  rng = np.random.default_rng(seed)
  d = mujoco.MjData(m)
  out = {k: [] for k in ("qpos", "qvel", "qacc", "M", "bias", "xpos", "xquat",
                         "xipos", "jacp", "jacr", "subcom", "jacsub", "inv")}
  for _ in range(n):
    qpos, qvel, qacc = random_state(m, rng)
    d.qpos[:], d.qvel[:], d.qacc[:] = qpos, qvel, qacc
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full)
    jacp = np.zeros((m.nbody, 3, m.nv))
    jacr = np.zeros((m.nbody, 3, m.nv))
    pts = d.xipos + 0.05  # off-com points
    for b in range(m.nbody):
      mujoco.mj_jac(m, d, jacp[b], jacr[b], pts[b], b)
    jacsub = np.zeros((3, m.nv))
    mujoco.mj_jacSubtreeCom(m, d, jacsub, 1)
    d.qacc[:] = qacc
    mujoco.mj_inverse(m, d)
    for k, v in (
      ("qpos", qpos), ("qvel", qvel), ("qacc", qacc), ("M", full),
      ("bias", d.qfrc_bias.copy()), ("xpos", d.xpos.copy()),
      ("xquat", d.xquat.copy()), ("xipos", d.xipos.copy()),
      ("jacp", jacp), ("jacr", jacr), ("subcom", d.subtree_com[1].copy()),
      ("jacsub", jacsub), ("inv", d.qfrc_inverse.copy()),
    ):
      out[k].append(v)
  return {k: np.stack(v) for k, v in out.items()}


@pytest.fixture(scope="module", params=list(MODELS))
def case(request):
  m = MODELS[request.param]
  # Inverse dynamics with passive forces off, so qfrc_inverse = M q̈ + bias.
  for flag in ("mjDSBL_DAMPER", "mjDSBL_SPRING", "mjDSBL_CONSTRAINT"):
    m.opt.disableflags |= getattr(mujoco.mjtDisableBit, flag)
  topo = Topology.from_mjmodel(m)
  p = BodyParams.from_mjmodel(m, topo)
  ref = _mj_reference(m, N_STATES)
  return request.param, m, topo, p, ref


def _t(x):
  return torch.as_tensor(x, dtype=torch.float64)


def test_fk(case):
  _, m, topo, p, ref = case
  kin = dyn.fk(topo, p, _t(ref["qpos"]))
  assert _rel(kin.xpos.numpy(), ref["xpos"]) < RTOL64
  assert _rel(kin.xipos.numpy(), ref["xipos"]) < RTOL64
  # quaternions up to sign
  dots = np.abs((kin.xquat.numpy() * ref["xquat"]).sum(-1))
  assert np.abs(dots - 1).max() < RTOL64


def test_fk_paths_agree(case):
  _, m, topo, p, ref = case
  q = _t(ref["qpos"])
  a, b = dyn.fk(topo, p, q, batched=True), dyn.fk(topo, p, q, batched=False)
  for f in ("xpos", "xquat", "dof_motion", "sinert"):
    assert torch.allclose(getattr(a, f), getattr(b, f), atol=1e-12)


def test_mass_matrix(case):
  _, m, topo, p, ref = case
  kin = dyn.fk(topo, p, _t(ref["qpos"]))
  M = dyn.mass_matrix(topo, kin, p)
  assert _rel(M.numpy(), ref["M"]) < RTOL64


def test_bias(case):
  _, m, topo, p, ref = case
  kin = dyn.fk(topo, p, _t(ref["qpos"]))
  bias = dyn.rnea(topo, kin, p, _t(ref["qvel"]))
  assert _rel(bias.numpy(), ref["bias"]) < RTOL64


def test_inverse_dynamics(case):
  _, m, topo, p, ref = case
  kin = dyn.fk(topo, p, _t(ref["qpos"]))
  qacc = _t(ref["qacc"])
  tau = dyn.rnea(topo, kin, p, _t(ref["qvel"]), qacc) + p.dof_armature * qacc
  assert _rel(tau.numpy(), ref["inv"]) < RTOL64


def test_jacobians(case):
  _, m, topo, p, ref = case
  kin = dyn.fk(topo, p, _t(ref["qpos"]))
  bodies = torch.arange(m.nbody)
  jacp, jacr = dyn.jacobian(kin, bodies, kin.xipos + 0.05)
  assert _rel(jacp.numpy(), ref["jacp"]) < RTOL64
  assert _rel(jacr.numpy(), ref["jacr"]) < RTOL64
  com, jsub = dyn.subtree_com(topo, kin, 1)
  assert _rel(com.numpy(), ref["subcom"]) < RTOL64
  assert _rel(jsub.numpy(), ref["jacsub"]) < RTOL64


def test_float32(case):
  _, m, topo, p, ref = case
  p32 = p.to(torch.float32)
  kin = dyn.fk(topo, p32, _t(ref["qpos"]).float())
  M = dyn.mass_matrix(topo, kin, p32)
  bias = dyn.rnea(topo, kin, p32, _t(ref["qvel"]).float())
  assert _rel(M.numpy(), ref["M"]) < 1e-4
  assert _rel(bias.numpy(), ref["bias"]) < 1e-4
