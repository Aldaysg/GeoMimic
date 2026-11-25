"""Deterministic full-clip evaluation of a checkpoint (SuperMimic App. F protocol).

  python -m geomimic.scripts.evaluate --checkpoint logs/<run>/latest.pt \
    --subset-yaml ~/datasets/seed_g1_npz50/subsets/7h.yaml
  python -m geomimic.scripts.evaluate \
    --checkpoint wandb:aldaysg-unam/geomimic/<run>-g1-ckpt:latest --subset-yaml ... \
    --log-to-run <wandb run id>

Held-out clips: `--exclude-yaml` drops the clips of another subset (BONES-SEED subsets
are nested, so `--subset-yaml 40h.yaml --exclude-yaml 7h.yaml --max-clips 3000` gives
clips a 7h-trained policy never saw, results under `.../40h-minus-7h`).

Writes `<out-dir>/clips.csv` (one row per episode), `per_clip.csv` (failure rate and
mean return per clip), `categories.csv`, `joints.csv` (per-joint effort means, see
`geomimic.eval.tracking`) and `summary.json`
(default out dir: `eval/<checkpoint name>/<dataset>/<subset>`), prints the summary, the
worst categories and the failed clips. `--log-to-run` adds the summary to that W&B
run's summary as `eval/<dataset>/<subset>/<metric>` and uploads the CSVs as an artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _subtract(subset: Path, exclude: Path, dest: Path) -> Path:
  """Writes `subset` without the clips of `exclude` (same order) to `dest`."""
  import yaml

  spec = yaml.safe_load(subset.read_text())
  drop = set(yaml.safe_load(exclude.read_text())["clips"])
  clips = [c for c in spec["clips"] if c not in drop]
  if not clips:
    raise SystemExit(f"{subset} has no clips outside {exclude}")
  dest.write_text(yaml.safe_dump({**spec, "clips": clips, "hours": None}))
  print(f"{len(clips)} of {len(spec['clips'])} clips of {subset.name} are not in {exclude.name}")
  return dest


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--checkpoint", required=True, help="path or wandb:<artifact>")
  ap.add_argument("--subset-yaml", required=True)
  ap.add_argument("--num-envs", type=int, default=1024)
  ap.add_argument("--max-clips", type=int, default=None, help="first N clips only")
  ap.add_argument("--exclude-yaml", default=None, help="drop this subset's clips")
  ap.add_argument("--repeats", type=int, default=3, help="episodes per clip")
  ap.add_argument(
    "--action-noise", type=float, default=0.0,
    help="std of Gaussian noise on executed actions (training-collection diagnostic)",
  )
  ap.add_argument("--out-dir", type=Path, default=None)
  ap.add_argument("--log-to-run", default=None, help="W&B run id to attach results to")
  ap.add_argument("--wandb-entity", default="aldaysg-unam")
  ap.add_argument("--wandb-project", default="geomimic")
  args = ap.parse_args()

  import torch

  from geomimic.eval.tracking import evaluate, per_category
  from geomimic.train.monitoring import resolve_resume

  torch.backends.cuda.preferred_linalg_library("cusolver")
  ckpt = resolve_resume(args.checkpoint, Path("logs/_wandb_resume"))
  subset = Path(args.subset_yaml).expanduser()
  ckpt_name = (
    args.checkpoint.split("/")[-1].replace(":", "_")
    if args.checkpoint.startswith("wandb:")
    else f"{Path(ckpt).parent.name}_{Path(ckpt).stem}"
  )
  key = f"{subset.parent.parent.name}/{subset.stem}"  # e.g. seed_g1_npz50/7h
  if args.exclude_yaml:
    key += f"-minus-{Path(args.exclude_yaml).stem}"
  if args.action_noise > 0:
    key += f"-noise{args.action_noise:g}"
  out = args.out_dir or Path("eval") / ckpt_name / key
  out.mkdir(parents=True, exist_ok=True)
  if args.exclude_yaml:
    subset = _subtract(subset, Path(args.exclude_yaml).expanduser(), out / "subset.yaml")

  res = evaluate(
    ckpt, str(subset), num_envs=args.num_envs, max_clips=args.max_clips,
    repeats=args.repeats, action_noise=args.action_noise,
  )
  cats = per_category(res.clips)
  res.clips.to_csv(out / "clips.csv", index=False)
  cats.to_csv(out / "categories.csv")
  res.joints.to_csv(out / "joints.csv", index=False)
  summary = {"checkpoint": args.checkpoint, "subset": str(subset), **res.summary}
  (out / "summary.json").write_text(json.dumps(summary, indent=2))

  s = res.summary
  print(
    f"\n{key}: {int(s['clips'])} clips x {int(s['repeats'])} | failed episodes "
    f"{int(s['failed'])} ({s['fail_rate']:.1%}); clips failing in any / all repeats "
    f"{int(s['clips_failed_any'])} / {int(s['clips_failed_all'])} | "
    f"return {s['return_norm_mean']:.4f} (frame-weighted "
    f"{s['return_norm_frame_weighted']:.4f}) | quality while alive "
    f"{s['step_quality_mean']:.4f} | frames completed {s['completion_frames']:.4f} | "
    f"D_act/(m g²) V2 {s['d_act_norm_mean']:.2f} V3 {s['d_act_v3_mean']:.2f} | Στ²/(m g)² {s['torque_sq_mean']:.3f} m² | "
    f"Σ|τq̇|/(m g) {s['abs_power_mean']:.3f} m/s"
  )
  print("\nworst categories:")
  print(cats.head(12).to_string(float_format=lambda x: f"{x:.3f}"))
  per_clip = res.clips.groupby(["clip", "category"]).agg(
    fail_rate=("completed", lambda c: float((~c).mean())),
    return_norm=("return_norm", "mean"),
    first_fail_step=("steps", "min"),
    clip_steps=("clip_steps", "first"),
  ).reset_index()
  per_clip.to_csv(out / "per_clip.csv", index=False)
  failed = per_clip[per_clip["fail_rate"] > 0].sort_values(["fail_rate", "return_norm"],
                                                           ascending=[False, True])
  if len(failed):
    print(f"\nclips that failed at least once ({len(failed)}):")
    print(failed.head(40).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
  print(f"\nresults in {out}")

  if args.log_to_run:
    import wandb

    run = wandb.init(
      entity=args.wandb_entity, project=args.wandb_project, id=args.log_to_run,
      resume="must",
    )
    for k, v in res.summary.items():
      run.summary[f"eval/{key}/{k}"] = v
    art = wandb.Artifact(f"eval-{run.name}-{key}".replace("/", "_"), type="eval")
    for f in ("clips.csv", "per_clip.csv", "categories.csv", "joints.csv", "summary.json"):
      art.add_file(str(out / f))
    run.log_artifact(art)
    run.finish()
    print(f"logged to W&B run {args.log_to_run}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
