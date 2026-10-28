# GeoMimic

Cross-embodiment humanoid motion tracking in which the body enters through its
Riemannian geometry. Design: [docs/GeoMimic_Refined_Proposal.md](docs/GeoMimic_Refined_Proposal.md);
agent brief and phase gates: [docs/IMPLEMENTATION_BRIEF.md](docs/IMPLEMENTATION_BRIEF.md);
decisions: [docs/DECISIONS.md](docs/DECISIONS.md); gate reports: `docs/gates/`.

The training loop, canonical joint layout, robot specs and simulator come from
[MorphMimic](https://github.com/lzyang2000/morphmimic) (SuperMimic on mjlab /
MuJoCo Warp), pinned in `pyproject.toml`. GeoMimic adds the modules below.

## Status

| Module | State |
|---|---|
| `geom/` geometry layer: FK, M (CRBA), RNEA, Jacobians, subtree CoM, Λ with eigenvalue floor, contact projector M̄_c⁻¹, reduced shape metric, PD torque, D_act (V2/V3), r_geo, EL residual, descriptor + population normalizer | done, tested vs MuJoCo |
| `bodies/params.py` `BodyParams` (one source of truth, MuJoCo field names, write-back to MjModel) | done, tested |
| MJWarp per-world field writer, procedural generator, validity filter | not started (Phase 2) |
| MorphMimic integration: r_geo in the imagined reward, D_act logging, descriptor adapter | not started (needs full env) |
| `wm/`, `policy/`, `train/`, `synergy/`, `retarget/`, `eval/` | empty packages |

## Setup

```bash
uv sync                      # Python 3.11, MorphMimic, mjlab 1.6.0, torch cu128
```

On machines without `cc`, export `CC=gcc-12` (Triton needs a C compiler).

## Tests and gate P0.3

```bash
export GEOMIMIC_ROBOT_XMLS=/path/to/morphmimic/src/morphmimic/robots   # optional: X2/T2
PYTHONPATH=src python -m pytest tests -q
PYTHONPATH=src python scripts/gate_p03.py --robots-dir "$GEOMIMIC_ROBOT_XMLS"
```

`tests/test_geom.py` compares against `mj_fullM`, `qfrc_bias`, `mj_inverse`, `mj_jac`
and `mj_jacSubtreeCom` on a synthetic tree, a one-joint-per-body tree and, when the
XMLs are available, X2 Ultra and T2. `tests/test_effort.py` covers the contact
projector against a MuJoCo weld, invariance of D_act / spec(M) / spec(Λ) to joint
order, sign and offset, free flight against MuJoCo's RK4, kinetic-energy
conservation, per-world parameter round trip, gradients and the descriptor.

## Conventions

MuJoCo's throughout: qpos/qvel layout, quaternions (w, x, y, z), free-joint angular
velocity in the body frame, `qfrc_bias` = C q̇ + g, armature inside M, world-frame
Jacobians. All geometry functions broadcast over leading batch dims of `BodyParams`
and configurations, are differentiable, and are CUDA-graph and `torch.compile` safe.
