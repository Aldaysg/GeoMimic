"""Gate P0.3 report: geometry layer accuracy vs MuJoCo and overhead vs the world model.

  PYTHONPATH=src python scripts/gate_p03.py [--robots-dir DIR] [--batch 4096]

Writes docs/gates/P0.3_geometry.md. Accuracy: max relative error of M, qfrc_bias and
mj_jac over random states (float64 and float32). Overhead: forward+backward time of
FK + M + bias + D_act (V2) at the given batch vs one SuperMimic world-model MLP step
(3×2048 hidden) on the same batch; both on the GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from models import random_state  # noqa: E402

from geomimic.bodies.params import BodyParams  # noqa: E402
from geomimic.geom import dynamics as dyn  # noqa: E402
from geomimic.geom.effort import actuated_to_dof, effort, pd_torque  # noqa: E402
from geomimic.geom.topology import Topology  # noqa: E402


def accuracy(m: mujoco.MjModel, n: int, dtype: torch.dtype) -> dict[str, float]:
  topo = Topology.from_mjmodel(m)
  p = BodyParams.from_mjmodel(m, topo, dtype=dtype)
  rng = np.random.default_rng(0)
  d = mujoco.MjData(m)
  qs, vs, ms, bs, jps = [], [], [], [], []
  for _ in range(n):
    q, v, _ = random_state(m, rng)
    d.qpos[:], d.qvel[:] = q, v
    mujoco.mj_forward(m, d)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, full)
    jp = np.zeros((m.nbody, 3, m.nv))
    for b in range(m.nbody):
      mujoco.mj_jac(m, d, jp[b], None, d.xipos[b], b)
    qs.append(q), vs.append(v), ms.append(full), bs.append(d.qfrc_bias.copy()), jps.append(jp)
  q = torch.tensor(np.stack(qs), dtype=dtype)
  v = torch.tensor(np.stack(vs), dtype=dtype)
  kin = dyn.fk(topo, p, q)
  out = {
    "M": (dyn.mass_matrix(topo, kin, p).double().numpy(), np.stack(ms)),
    "bias": (dyn.rnea(topo, kin, p, v).double().numpy(), np.stack(bs)),
    "jacp": (
      dyn.jacobian(kin, torch.arange(m.nbody), kin.xipos)[0].double().numpy(),
      np.stack(jps),
    ),
  }
  return {k: float(np.abs(a - b).max() / np.abs(b).max()) for k, (a, b) in out.items()}


def _time(fn, reps: int = 20) -> float:
  for _ in range(3):
    fn()
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for _ in range(reps):
    fn()
  torch.cuda.synchronize()
  return (time.perf_counter() - t0) / reps


def _graphed(fn):
  """Capture fn (forward + backward) in a CUDA graph; return a replay callable.
  MorphMimic's trainer captures its updates the same way, so this is the cost that
  matters inside the loop; eager timing is dominated by kernel launches."""
  s = torch.cuda.Stream()
  s.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(s):
    for _ in range(3):
      fn()
  torch.cuda.current_stream().wait_stream(s)
  g = torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):
    fn()
  return g.replay


def _mlp(sizes: list[int], dev: str) -> torch.nn.Sequential:
  layers: list[torch.nn.Module] = []
  for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
    layers.append(torch.nn.Linear(a, b))
    if i < len(sizes) - 2:
      layers.append(torch.nn.ELU())
  return torch.nn.Sequential(*layers).to(dev)


def overhead(m: mujoco.MjModel, batch: int) -> dict[str, float]:
  """Times in seconds: geometry (eager / graphed / compiled+graphed) and the two
  references (world model alone; world model + policy encoder + decoder), graphed."""
  dev = "cuda"
  topo = Topology.from_mjmodel(m).to(dev, torch.float32)
  p = BodyParams.from_mjmodel(m, topo, dtype=torch.float32, device=dev)
  rng = np.random.default_rng(0)
  qs, vs = zip(*[random_state(m, rng)[:2] for _ in range(64)])
  idx = rng.integers(0, 64, batch)
  q = torch.tensor(np.stack(qs)[idx], dtype=torch.float32, device=dev).requires_grad_()
  v = torch.tensor(np.stack(vs)[idx], dtype=torch.float32, device=dev).requires_grad_()
  a = (torch.randn(batch, topo.nact, device=dev) * 0.3).requires_grad_()

  def geom_loss(q, v, a):
    kin = dyn.fk(topo, p, q)
    M = dyn.mass_matrix(topo, kin, p)
    bias = dyn.rnea(topo, kin, p, v)
    tau = actuated_to_dof(topo, pd_torque(topo, p, q, v, a))
    return effort(M, tau).sum() + bias.square().sum()

  compiled = torch.compile(geom_loss)
  out = {
    "geom_eager": _time(lambda: geom_loss(q, v, a).backward()),
    "geom_graph": _time(_graphed(lambda: geom_loss(q, v, a).backward())),
    "geom_comp": _time(_graphed(lambda: compiled(q, v, a).backward())),
  }

  # SuperMimic sizes (brief §1): WM 3×2048 on state+action+context (~400-D); encoder
  # (2048, 1024, 512, 256) on 10 future frames of 14 bodies (~10×14×18 = 2520-D) -> 32;
  # decoder (2048, 1024, 512, 256) on z + 10-step obs history (32 + 930) -> 29.
  wm = _mlp([400, 2048, 2048, 2048, 2 * m.nv + 20], dev)
  enc = _mlp([2520, 2048, 1024, 512, 256, 32], dev)
  dec = _mlp([962, 2048, 1024, 512, 256, 29], dev)
  x_wm = torch.randn(batch, 400, device=dev, requires_grad=True)
  x_enc = torch.randn(batch, 2520, device=dev)
  x_obs = torch.randn(batch, 930, device=dev)

  def wm_step():
    wm(x_wm).square().sum().backward()

  def imagined_step():
    z = torch.tanh(enc(x_enc))
    act = dec(torch.cat([z, x_obs], -1))
    wm(torch.cat([x_wm[:, :-29], act], -1)).square().sum().backward()

  out["wm"] = _time(_graphed(wm_step))
  out["imagined"] = _time(_graphed(imagined_step))
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--robots-dir", type=Path, default=None)
  ap.add_argument("--batch", type=int, default=4096)
  ap.add_argument("--states", type=int, default=1000)
  args = ap.parse_args()

  from models import robot_xmls, synthetic_model
  import os

  if args.robots_dir:
    os.environ["GEOMIMIC_ROBOT_XMLS"] = str(args.robots_dir)
  models = {"synthetic": synthetic_model()}
  for k, path in robot_xmls().items():
    models[k] = mujoco.MjModel.from_xml_path(str(path))

  lines = [
    "# Gate P0.3 — geometry layer vs MuJoCo",
    "",
    f"MuJoCo {mujoco.__version__}, torch {torch.__version__}, "
    f"GPU {torch.cuda.get_device_name() if torch.cuda.is_available() else 'none'}.",
    f"Code hash (src/geomimic/geom): `{_code_hash()}`. Seed 0, {args.states} random "
    "states per model (random base pose, joints uniform in range, q̇ ~ N(0, 2²)).",
    "",
    "## Accuracy (max |ours − MuJoCo| / max |MuJoCo|)",
    "",
    "| model | nv | dtype | M | qfrc_bias | jacp | pass |",
    "|---|---|---|---|---|---|---|",
  ]
  ok = True
  for name, m in models.items():
    for dtype, tol in ((torch.float64, 1e-6), (torch.float32, 1e-4)):
      acc = accuracy(m, args.states, dtype)
      passed = max(acc.values()) < tol
      ok &= passed
      lines.append(
        f"| {name} | {m.nv} | {str(dtype).split('.')[-1]} | {acc['M']:.1e} | "
        f"{acc['bias']:.1e} | {acc['jacp']:.1e} | {'yes' if passed else 'NO'} |"
      )
  if torch.cuda.is_available():
    lines += [
      "",
      f"## Overhead at batch {args.batch} (forward + backward, float32)",
      "",
      "Geometry = FK + M + bias (RNEA) + PD torque + D_act (V2): everything the "
      "effort reward and the structured world model need per imagined step. "
      "Eager = plain PyTorch; graphed = captured in a CUDA graph; compiled = "
      "`torch.compile` then graphed (MorphMimic's trainer compiles and graphs its "
      "updates, so this is the in-loop cost). References, graphed: WM = SuperMimic "
      "world-model MLP (3×2048); imagined step = WM + policy encoder + decoder "
      "(SuperMimic sizes). Gate: compiled geometry < 25% of the imagined step.",
      "",
      "| model | geom eager | geom graphed | geom compiled | WM | imagined step |"
      " compiled / WM | compiled / imagined | < 25% |",
      "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in models.items():
      o = overhead(m, args.batch)
      r_wm, r_im = o["geom_comp"] / o["wm"], o["geom_comp"] / o["imagined"]
      lines.append(
        f"| {name} | {1e3 * o['geom_eager']:.1f} ms | {1e3 * o['geom_graph']:.1f} ms |"
        f" {1e3 * o['geom_comp']:.1f} ms | {1e3 * o['wm']:.1f} ms |"
        f" {1e3 * o['imagined']:.1f} ms | {r_wm:.2f} | {r_im:.2f} |"
        f" {'yes' if r_im < 0.25 else 'NO'} |"
      )
  lines += ["", f"**Accuracy part of gate: {'PASS' if ok else 'FAIL'}.**", ""]
  out = ROOT / "docs/gates/P0.3_geometry.md"
  out.write_text("\n".join(lines))
  print("\n".join(lines))


def _code_hash() -> str:
  h = hashlib.sha256()
  for f in sorted((ROOT / "src/geomimic/geom").glob("*.py")):
    h.update(f.read_bytes())
  return h.hexdigest()[:12]


if __name__ == "__main__":
  main()
