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
| `bodies/robots.py` `RobotGeometry`: MorphMimic robot → geometry layer (entity model with armature, entity actuator gains, canonical ↔ native maps, foot contacts) | done, tested on G1/X2/T2 |
| `train/geo_reward.py` r_geo in MorphMimic's imagined reward (V2/V3, flight scaling), D_act logging; `scripts/train.py` entry | done; not yet run end to end (no motion data on this machine) |
| Descriptor adapter (canonical poses / points from `RobotSpec`), MJWarp per-world field writer, procedural generator, validity filter | not started (Phase 2) |
| `wm/`, `policy/`, `synergy/`, `retarget/`, `eval/`, `sim/`, `data/` | empty packages |

## Setup

```bash
uv sync                      # Python 3.11, MorphMimic, mjlab 1.6.0, torch cu128
```

On machines without `cc`, export `CC=gcc-12` (Triton needs a C compiler).

## Data

**LAFAN1 (G1, 40 clips, 2.45 h)** — Unitree's retargets, ungated on Hugging Face
(retargets BSD-3; motions Ubisoft LAFAN1, CC BY-NC-ND 4.0):

```bash
mkdir -p ~/datasets/lafan1_retarget && cd ~/datasets/lafan1_retarget
B=https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main
curl -s "https://huggingface.co/api/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/main/g1" \
  | python3 -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]" \
  | while read f; do curl -sfL --create-dirs -o "$f" "$B/$f"; done
cd - && python -m geomimic.data.lafan1 --csv-dir ~/datasets/lafan1_retarget/g1 \
  --out-dir ~/datasets/lafan1_g1_npz50          # -> subsets/all.yaml
```

**BONES-SEED** (`bones-studio/seed`) is gated: log in to Hugging Face, accept its
license, then follow MorphMimic's README (`convert_seed`, `build_subsets`).

## Train with the effort prior

```bash
CC=gcc-12 python -m geomimic.scripts.train --subset-yaml ~/datasets/lafan1_g1_npz50/subsets/all.yaml --gpu 0 \
  --geo-weight 0 --run-name g1_log_dact          # log geo/d_act_norm only
CC=gcc-12 python -m geomimic.scripts.train --subset-yaml ~/datasets/lafan1_g1_npz50/subsets/all.yaml --gpu 0 \
  --geo-weight 0.05 --geo-variant v3 --run-name g1_geo_w0.05
```

All MorphMimic flags pass through. Single robot, single GPU for now.

**Monitoring and checkpoints (W&B).** Add `--wandb`: metrics go to W&B (project
`geomimic`, entity `aldaysg-unam`; `--wandb-project` / `--wandb-entity` to change) and
TensorBoard (`logs/<run>`), and every checkpoint (every `--ckpt-every` iterations,
at the end, and on demand) is uploaded as a model artifact `<run>-<robot>-ckpt`
with aliases `latest` and `it<N>` (`--no-wandb-ckpt` keeps them local only;
≈ 226 MB each). Save on demand while training:

```bash
python -m geomimic.scripts.ckpt logs/<run>          # save after the current iteration
python -m geomimic.scripts.ckpt logs/<run> --stop   # save, then stop cleanly
```

(or `kill -USR1` / `kill -USR2` the pid in `logs/<run>/train.pid`). Resume from a
local file with `--resume logs/<run>/latest.pt`, or from W&B with
`--resume wandb:aldaysg-unam/geomimic/<run>-g1-ckpt:latest` (any alias, e.g. `it4000`).

**20 GB GPU / ~12 GB RAM** (e.g. RTX 4000 Ada): the paper's 4096 envs × 4096
imagined rollouts run out of GPU memory when the policy phase starts. Use

```bash
--num-envs 2048 --imag-batch 2048 --wm-batch 2048
```

Measured on LAFAN1 with r_geo on: peak 17.0 GB GPU, 6.9 GB host RAM, 1.43 it/s.
Half the paper's imagination batch, so curves are not directly comparable with
its 4096. Data
preparation is MorphMimic's (`morphmimic.scripts.convert_seed`, `build_subsets`).

## Tests and gate P0.3

```bash
CC=gcc-12 python -m pytest tests -q
CC=gcc-12 python scripts/gate_p03.py
```

`tests/test_geom.py` compares against `mj_fullM`, `qfrc_bias`, `mj_inverse`, `mj_jac`
and `mj_jacSubtreeCom` on a synthetic tree, a one-joint-per-body tree, X2 Ultra and
T2 (from the installed MorphMimic, or `GEOMIMIC_ROBOT_XMLS`). `tests/test_robots.py`
checks the MorphMimic adapter on G1/X2/T2 (M with armature vs the mjlab entity model,
PD torque vs MuJoCo actuators, canonical round trip, base-pose invariance of D_act,
contact labels, the reward wrapper). `tests/test_effort.py` covers the contact
projector against a MuJoCo weld, invariance of D_act / spec(M) / spec(Λ) to joint
order, sign and offset, free flight against MuJoCo's RK4, kinetic-energy
conservation, per-world parameter round trip, gradients and the descriptor.

## Conventions

MuJoCo's throughout: qpos/qvel layout, quaternions (w, x, y, z), free-joint angular
velocity in the body frame, `qfrc_bias` = C q̇ + g, armature inside M, world-frame
Jacobians. All geometry functions broadcast over leading batch dims of `BodyParams`
and configurations, are differentiable, and are CUDA-graph and `torch.compile` safe.
