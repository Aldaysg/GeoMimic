"""Train MorphMimic (SuperMimic loop) with GeoMimic's effort prior and D_act logging.

All MorphMimic flags pass through (`python -m morphmimic.scripts.train --help`); the
GeoMimic flags are:

  --geo-weight W        r_geo weight (default 0: log D_act only, reward unchanged)
  --geo-variant V       v2 | v3: unprojected or foot-contact-projected D_act (default
                        v3); torque | power: Σ τ² or Σ |τ q̇| baseline penalties
  --geo-flight-scale S  weight factor on flight frames (default 0.25)
  --wandb-project P     W&B project (default "geomimic"; used with MorphMimic's --wandb)
  --wandb-entity E      W&B entity (default "aldaysg-unam")
  --no-wandb-ckpt       do not upload checkpoints as W&B artifacts
  --wandb-run-id ID     continue logging into this existing W&B run (use with --resume)
  --supermimic-official the official SuperMimic recipe (`geomimic.train.official`):
                        constant LR (--lr-final-frac 1), Linear→LayerNorm→GELU blocks
                        (--act gelu), Muon on hidden Linear weights + Adam on the rest.
                        The Phase 2 baseline (docs/FINDINGS.md §5); pass it again on
                        resume (its checkpoints do not load without it)

Monitoring and checkpoints (see `geomimic.train.monitoring`): with --wandb every metric
goes to W&B and every checkpoint (every --ckpt-every iterations, at the end, and on
demand) is uploaded as a W&B model artifact. Save on demand with
`python -m geomimic.scripts.ckpt <run_dir> [--stop]` or `kill -USR1|-USR2 <pid>`.
Resume from W&B with `--resume wandb:<entity>/<project>/<run>-<robot>-ckpt:latest`.

Example (G1, LAFAN1 subset, single GPU):
  CC=gcc-12 python -m geomimic.scripts.train --subset-yaml $LAFAN1 --gpu 0 \
    --geo-weight 0.05 --run-name geo_w0.05 --wandb

Single-robot, single-GPU runs only for now: the multi-GPU / multi-robot path launches
MorphMimic's own worker function, which has no hook for the reward wrapper yet.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from dataclasses import fields

import numpy as np
import torch
import tyro


def main() -> None:
  from mjlab.utils.torch import configure_torch_backends
  from morphmimic.scripts.gpu_guard import select_gpus
  from morphmimic.scripts.train import TrainArgs, explicit_fields
  from morphmimic.train.trainer import TrainCfg, Trainer

  from geomimic.bodies.robots import RobotGeometry
  from geomimic.train.geo_reward import (
    GeoReward,
    GeoRewardCfg,
    install_geo_logging,
    install_geo_reward,
  )
  from geomimic.train.monitoring import (
    OnDemandCheckpoint,
    StopTraining,
    check_wandb_access,
    configure_wandb,
    install_wandb_extras,
    resolve_resume,
  )
  from geomimic.train.official import (
    OFFICIAL_ARGS,
    install_muon,
    ln_first_blocks,
    uses_ln_first,
  )

  ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
  ap.add_argument("--geo-weight", type=float, default=0.0)
  ap.add_argument("--geo-variant", choices=("v2", "v3", "torque", "power"), default="v3")
  ap.add_argument("--geo-flight-scale", type=float, default=0.25)
  ap.add_argument("--wandb-project", default="geomimic")
  ap.add_argument("--wandb-entity", default="aldaysg-unam")
  ap.add_argument("--no-wandb-ckpt", action="store_true")
  ap.add_argument("--wandb-run-id", default=None)
  ap.add_argument("--supermimic-official", action="store_true")
  geo_args, rest = ap.parse_known_args()
  if geo_args.supermimic_official:
    for flag, value in OFFICIAL_ARGS.items():
      if not any(a == flag or a.startswith(flag + "=") for a in rest):
        rest += [flag, value]
  args = tyro.cli(TrainArgs, args=rest)
  if args.gpu_ids is not None and len(args.gpu_ids) > 1:
    raise SystemExit("geomimic.scripts.train supports one GPU; drop --gpu-ids")
  if args.robots is not None:
    raise SystemExit("geomimic.scripts.train supports one robot; use --robot")
  select_gpus([args.gpu], args.allow_any_gpu)
  cfg = TrainCfg(**{f.name: getattr(args, f.name) for f in fields(TrainCfg)})
  configure_wandb(geo_args.wandb_project, geo_args.wandb_entity)
  if cfg.wandb or (args.resume or "").startswith("wandb:"):
    user = check_wandb_access(geo_args.wandb_entity)  # before minutes of setup
    print(f"[geomimic] W&B: {user} -> {geo_args.wandb_entity}/{geo_args.wandb_project}")
  if geo_args.wandb_run_id:  # wandb.init reads these: append to that run
    os.environ["WANDB_RUN_ID"] = geo_args.wandb_run_id
    os.environ["WANDB_RESUME"] = "allow"

  configure_torch_backends()
  # MAGMA's batched solvers (torch's default here) assert under CUDA-graph replay;
  # cuSOLVER is graph-safe and is what the geometry layer is tested with.
  torch.backends.cuda.preferred_linalg_library("cusolver")
  random.seed(cfg.seed)
  np.random.seed(cfg.seed)
  torch.manual_seed(cfg.seed)
  device = "cuda:0"
  with ln_first_blocks(geo_args.supermimic_official):
    trainer = Trainer(cfg, device)
  if geo_args.supermimic_official:
    muon = install_muon(trainer)
    print(f"[geomimic] official SuperMimic recipe: act {cfg.act}, lr_final_frac "
          f"{cfg.lr_final_frac}, LayerNorm-first blocks, Muon/Adam tensors {muon}",
          flush=True)
  on_demand = None
  try:
    resume = resolve_resume(args.resume, trainer.run_dir.parent / "_wandb_resume")
    if resume is not None:
      policy_sd = torch.load(resume, map_location="cpu", weights_only=False)["policy"]
      if uses_ln_first(policy_sd) != geo_args.supermimic_official:
        raise SystemExit(
          f"{resume} was trained {'with' if uses_ln_first(policy_sd) else 'without'} "
          f"--supermimic-official; resume it the same way"
        )
      del policy_sd
      trainer.load(resume, explicit=explicit_fields(rest))
    geom = RobotGeometry.from_registry(cfg.robot, device=device)
    geo_cfg = GeoRewardCfg(
      weight=geo_args.geo_weight,
      variant=geo_args.geo_variant,
      flight_scale=geo_args.geo_flight_scale,
    )
    install_geo_reward(trainer.wm, GeoReward(geom, geo_cfg))
    install_geo_logging(trainer, geom)
    install_wandb_extras(
      trainer, {"geo": geo_cfg, "supermimic_official": geo_args.supermimic_official},
      upload=not geo_args.no_wandb_ckpt,
    )
    on_demand = OnDemandCheckpoint(trainer)
    print(
      f"[geomimic] {cfg.robot}: {geo_cfg}; run dir {trainer.run_dir}; on-demand save:"
      f" python -m geomimic.scripts.ckpt {trainer.run_dir}",
      flush=True,
    )
    try:
      trainer.train()
    except StopTraining as e:
      print(f"[geomimic] {e}", flush=True)
  finally:
    if on_demand is not None:
      on_demand.close()
    trainer.close()


if __name__ == "__main__":
  sys.exit(main())
