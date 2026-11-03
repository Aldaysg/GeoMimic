#!/usr/bin/env bash
# Deterministic full-clip evaluation of a checkpoint (geomimic.scripts.evaluate).
#
#   bash scripts/evaluate.sh <checkpoint> <dataset> [extra flags]
#
# checkpoint: a path, or wandb:aldaysg-unam/geomimic/<run>-g1-ckpt:<alias>
# dataset:    lafan1 | seed:<subset> | seed:<subset>-minus-<subset> (held-out clips) |
#             a subset yaml path
# extra:      e.g. --repeats 5 --max-clips 3000 --log-to-run <wandb run id>
# Examples (the 7h run, W&B id kht7jgr0):
#   bash scripts/evaluate.sh wandb:aldaysg-unam/geomimic/g1_seed7h_w0-g1-ckpt:latest \
#     seed:7h --log-to-run kht7jgr0
#   bash scripts/evaluate.sh wandb:aldaysg-unam/geomimic/g1_seed7h_w0-g1-ckpt:latest \
#     seed:40h-minus-7h --max-clips 3000 --log-to-run kht7jgr0
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { sed -n '2,15p' "$0"; exit 2; }
source scripts/env.sh
CKPT=$1; DATASET=$2; shift 2
EXTRA=()
case "$DATASET" in
  lafan1) YAML="$DATA_DIR/lafan1_g1_npz50/subsets/all.yaml" ;;
  seed:*-minus-*)
    s=${DATASET#seed:}
    YAML="$DATA_DIR/seed_g1_npz50/subsets/${s%%-minus-*}.yaml"
    EXTRA=(--exclude-yaml "$DATA_DIR/seed_g1_npz50/subsets/${s#*-minus-}.yaml") ;;
  seed:*) YAML="$DATA_DIR/seed_g1_npz50/subsets/${DATASET#seed:}.yaml" ;;
  *) YAML="$DATASET" ;;
esac
exec uv run python -m geomimic.scripts.evaluate --checkpoint "$CKPT" \
  --subset-yaml "$YAML" --num-envs "$NUM_ENVS" "${EXTRA[@]}" "$@"
