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
| `train/geo_reward.py` r_geo in MorphMimic's imagined reward (V2/V3, flight scaling), torque / power baselines, effort logging; `scripts/train.py` entry | done; w = 0 baseline trained (LAFAN1, BONES-SEED 7h), P1.1 sweep ready |
| Descriptor adapter (canonical poses / points from `RobotSpec`), MJWarp per-world field writer, procedural generator, validity filter | not started (Phase 2) |
| `data/`: LAFAN1 converter, dataset downloads; `scripts/`: install, train, resume, memory probe | done |
| `eval/` deterministic full-clip evaluation (return, failures, three effort measures) | done |
| `wm/`, `policy/`, `synergy/`, `retarget/`, `sim/` | empty packages |

## Setup on a new machine

```bash
git clone git@github.com:Aldaysg/GeoMimic.git && cd GeoMimic
bash scripts/install.sh                # uv env, W&B login check, LAFAN1, tests
bash scripts/install.sh --bones-seed   # also BONES-SEED (see below)
bash scripts/mem_probe.sh              # check the batch preset fits this GPU
```

Needs an NVIDIA driver ≥ 570 (CUDA 12.8 wheels, required for RTX 50xx), git, curl
and a C compiler (`sudo apt install build-essential`); `uv` is installed if missing.
`scripts/env.sh` (sourced by every script) finds the compiler for Triton and sets
batch sizes from GPU memory; override with `NUM_ENVS`, `IMAG_BATCH`, `WM_BATCH`.
It also drops `PYTHONPATH` for the run: a sourced ROS 2 setup (`/opt/ros/...`) puts its
Python 3.12 packages there, which break the project's Python 3.11 environment (e.g.
pytest loading ROS's `launch_testing` plugin: `No module named 'lark'`).

| GPU memory | envs | imagined rollouts | WM batch | status |
|---|---|---|---|---|
| ≥ 40 GB | 4096 | 4096 | 2048 | paper setting |
| ≥ 20 GB | 2048 | 2048 | 2048 | measured: 17.0 GB peak |
| ≥ 16 GB (RTX 5080) | 2048 | 1536 | 2048 | estimated ≈ 14.4 GB: run `mem_probe.sh` |
| less | 1024 | 1024 | 1024 | |

## Data

`scripts/install.sh` runs these (`geomimic.data.download`):

- **LAFAN1** (G1, 40 clips, 2.45 h): Unitree's ungated retargets (BSD-3; motions
  Ubisoft LAFAN1, CC BY-NC-ND 4.0) → `~/datasets/lafan1_g1_npz50/subsets/all.yaml`.
  `python -m geomimic.data.download lafan1`
- **BONES-SEED** (G1, 129k clips after filtering, ≈ 263 h): gated. Accept the license
  on huggingface.co/datasets/bones-studio/seed, run `uv run hf auth login`, then
  `python -m geomimic.data.download bones-seed [--delete-archives]`. Downloads
  `g1.tar.gz` (23.5 GB), converts with MorphMimic's `convert_seed` (≈ 91 GB of npz;
  ≈ 220 GB free needed during conversion) and writes subsets `tiny, 1h, 7h, 40h,
  all` to `~/datasets/seed_g1_npz50/subsets/`.

## Run training

```bash
# Continue the interrupted G1 LAFAN1 baseline from its latest W&B checkpoint
# (same W&B run and artifact):
nohup bash scripts/resume_baseline.sh > logs/g1_lafan1_baseline_w0_resume.out 2>&1 &

# New run: bash scripts/train_new.sh <run_name> [lafan1|seed:<subset>|<yaml>] [flags]
nohup bash scripts/train_new.sh g1_seed7h_w0 seed:7h --geo-weight 0 > logs/g1_seed7h_w0.out 2>&1 &

# Save now / save and stop a running training:
uv run python -m geomimic.scripts.ckpt logs/<run_name> [--stop]
```

BONES-SEED's motion library lives on the GPU: the full set needs ≈ 25 GB for it
alone (MorphMimic: 51–58 GB per GPU at 4096 envs, 120–130 GB host RAM), so on a
16–20 GB card use the `7h` or `40h` subsets (`train_new.sh` adds
`--library-dtype float16` for them) and check with
`bash scripts/mem_probe.sh $NUM_ENVS $IMAG_BATCH $WM_BATCH seed:40h`.

## Evaluate

Deterministic full-clip evaluation (SuperMimic App. F): every clip played from frame 0
with the deterministic policy, no randomization or noise, floor friction 1.0, no
actuator delay, until the clip ends or the robot fails. The GPU simulation is not
bit-reproducible, so each clip runs `--repeats` times (default 3) and failures are
reported as rates.

```bash
bash scripts/evaluate.sh <checkpoint> <dataset> [--repeats 5] [--log-to-run <id>]
# the 7h BONES-SEED run on its training clips and on clips it never saw:
bash scripts/evaluate.sh wandb:aldaysg-unam/geomimic/g1_seed7h_w0-g1-ckpt:latest seed:7h --log-to-run kht7jgr0
bash scripts/evaluate.sh wandb:aldaysg-unam/geomimic/g1_seed7h_w0-g1-ckpt:latest seed:40h-minus-7h --max-clips 3000 --log-to-run kht7jgr0
```

Results go to `eval/<checkpoint>/<dataset>/<subset>/` (`summary.json`, `per_clip.csv`,
`categories.csv`, `clips.csv`) and, with `--log-to-run`, to that W&B run's summary
(`eval/<dataset>/<subset>/...`) plus an `eval` artifact. Reported: normalized return
Σr / (R_max · clip length) (failures score low), failure rate, clips failing in any /
all repeats, tracking quality while alive, fraction of frames completed, mean
D_act/(m g²), and the same per motion category.

## Train with the effort prior

```bash
CC=gcc-12 python -m geomimic.scripts.train --subset-yaml ~/datasets/lafan1_g1_npz50/subsets/all.yaml --gpu 0 \
  --geo-weight 0 --run-name g1_log_dact          # log geo/d_act_norm only
CC=gcc-12 python -m geomimic.scripts.train --subset-yaml ~/datasets/lafan1_g1_npz50/subsets/all.yaml --gpu 0 \
  --geo-weight 0.05 --geo-variant v3 --run-name g1_geo_w0.05
```

All MorphMimic flags pass through. Single robot, single GPU for now.
`--geo-variant torque` / `power` swap r_geo for the hand-tuned baselines
−w·dt·Σ τ²/(m g)² and −w·dt·Σ |τ q̇|/(m g).

**Phase 1 sweep (gate P1.1)**: 10 runs of 120k iterations on LAFAN1 (V3 at three
weights, V2, torque and power baselines at matched weights), one queue on the
training machine (≈ 11.5 h per run on the RTX 5080):

```bash
nohup bash scripts/sweep_p11.sh > logs/sweep_p11.out 2>&1 &
```

Evaluate each finished run at `it100000` and `it120000` from any machine with
`scripts/evaluate.sh wandb:aldaysg-unam/geomimic/<run>-g1-ckpt:it100000 lafan1
--repeats 5` (the w = 0 control is `g1_lafan1_baseline_w0` at the same iterations).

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
bash -c 'source scripts/env.sh && uv run python -m pytest tests -q'
bash -c 'source scripts/env.sh && uv run python scripts/gate_p03.py'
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
