"""Delete intermediate checkpoint artifacts from W&B, keeping the ones results rest on.

  uv run python -m geomimic.scripts.wandb_prune            # dry run: what would go, GB freed
  uv run python -m geomimic.scripts.wandb_prune --delete   # delete (permanent)

Kept per collection (`<run>-g1-ckpt`), docs/DECISIONS.md 2026-11-25:
  - every run: the `latest` version (resume) and it 100k / 120k (the P1.1 evals);
  - second sweep (`g1_lafan1_nn_*`): every 20k, for learning-curve evals later;
  - LAFAN1 baseline: 12k, 40k, 100k, 120k, 200k, 260k, 320k (evaluated in the log);
  - everything not a checkpoint collection (eval tables, run history) is untouched.
"""

from __future__ import annotations

import argparse
import re

ENTITY_PROJECT = "aldaysg-unam/geomimic"
BASELINE_KEEP = {12_000, 40_000, 100_000, 120_000, 200_000, 260_000, 320_000}


def keep_its(collection: str) -> set[int]:
  run = collection.removesuffix("-g1-ckpt")
  keep = {100_000, 120_000}
  if run.startswith("g1_lafan1_nn_"):
    keep |= set(range(20_000, 120_001, 20_000))
  if run == "g1_lafan1_baseline_w0":
    keep |= BASELINE_KEEP
  return keep


def iteration(aliases: list[str]) -> int | None:
  for a in aliases:
    if m := re.fullmatch(r"it(\d+)", a):
      return int(m.group(1))
  return None


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--delete", action="store_true", help="delete; without it, only report")
  args = ap.parse_args()

  import wandb

  api = wandb.Api(timeout=120)
  freed = kept = 0.0
  for c in api.artifact_type("model", ENTITY_PROJECT).collections():
    if not c.name.endswith("-g1-ckpt"):
      continue
    keep = keep_its(c.name)
    gone = []
    for v in c.artifacts():
      it = iteration(v.aliases)
      if "latest" in v.aliases or it is None or it in keep:
        kept += v.size / 1e9
      else:
        gone.append(v)
    size = sum(v.size for v in gone) / 1e9
    freed += size
    print(f"{c.name:40s} delete {len(gone):3d} versions {size:5.1f} GB, keep its "
          f"{sorted(k // 1000 for k in keep)}k + latest")
    if args.delete:
      for v in gone:
        v.delete(delete_aliases=True)
  verb = "deleted" if args.delete else "would delete"
  print(f"{verb} {freed:.1f} GB; kept {kept:.1f} GB of checkpoints")


if __name__ == "__main__":
  main()
