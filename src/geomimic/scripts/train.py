"""Train MorphMimic (SuperMimic loop) with GeoMimic's effort prior and D_act logging.

All MorphMimic flags pass through (`python -m morphmimic.scripts.train --help`); the
GeoMimic flags are:

  --geo-weight W        r_geo weight (default 0: log D_act only, reward unchanged)
  --geo-variant v2|v3   unprojected or foot-contact-projected D_act (default v3)
  --geo-flight-scale S  weight factor on flight frames (default 0.25)

Example (G1, LAFAN1 subset, single GPU):
  CC=gcc-12 python -m geomimic.scripts.train --subset-yaml $LAFAN1 --gpu 0 \
    --geo-weight 0.05 --run-name geo_w0.05

Single-robot, single-GPU runs only for now: the multi-GPU / multi-robot path launches
MorphMimic's own worker function, which has no hook for the reward wrapper yet.
"""

from __future__ import annotations

import argparse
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

  ap = argparse.ArgumentParser(add_help=False)
  ap.add_argument("--geo-weight", type=float, default=0.0)
  ap.add_argument("--geo-variant", choices=("v2", "v3"), default="v3")
  ap.add_argument("--geo-flight-scale", type=float, default=0.25)
  geo_args, rest = ap.parse_known_args()
  args = tyro.cli(TrainArgs, args=rest)
  if args.gpu_ids is not None and len(args.gpu_ids) > 1:
    raise SystemExit("geomimic.scripts.train supports one GPU; drop --gpu-ids")
  if args.robots is not None:
    raise SystemExit("geomimic.scripts.train supports one robot; use --robot")
  select_gpus([args.gpu], args.allow_any_gpu)
  cfg = TrainCfg(**{f.name: getattr(args, f.name) for f in fields(TrainCfg)})

  configure_torch_backends()
  # MAGMA's batched solvers (torch's default here) assert under CUDA-graph replay;
  # cuSOLVER is graph-safe and is what the geometry layer is tested with.
  torch.backends.cuda.preferred_linalg_library("cusolver")
  random.seed(cfg.seed)
  np.random.seed(cfg.seed)
  torch.manual_seed(cfg.seed)
  device = "cuda:0"
  trainer = Trainer(cfg, device)
  try:
    if args.resume is not None:
      trainer.load(args.resume, explicit=explicit_fields(rest))
    geom = RobotGeometry.from_registry(cfg.robot, device=device)
    geo_cfg = GeoRewardCfg(
      weight=geo_args.geo_weight,
      variant=geo_args.geo_variant,
      flight_scale=geo_args.geo_flight_scale,
    )
    install_geo_reward(trainer.wm, GeoReward(geom, geo_cfg))
    install_geo_logging(trainer, geom)
    print(f"[geomimic] {cfg.robot}: {geo_cfg}; run dir {trainer.run_dir}", flush=True)
    trainer.train()
  finally:
    trainer.close()


if __name__ == "__main__":
  sys.exit(main())
