#!/usr/bin/env bash
# Start a new G1 training run, logged and checkpointed to W&B.
#
#   bash scripts/train_new.sh <run_name> [dataset] [extra train flags]
#
# dataset: lafan1 (default) | seed:<subset> (BONES-SEED: tiny, 1h, 7h, 40h, all) |
#          a subset yaml path. Batch sizes follow this GPU (scripts/env.sh).
# Examples:
#   bash scripts/train_new.sh g1_seed7h_w0 seed:7h --geo-weight 0
#   bash scripts/train_new.sh g1_lafan1_geo_w0.01 lafan1 --geo-weight 0.01
#   nohup bash scripts/train_new.sh g1_seed7h_w0 seed:7h > logs/g1_seed7h_w0.out 2>&1 &
#
# BONES-SEED adds `--library-dtype float16` (halves the reference-motion memory). The
# full set needs ≈ 25 GB of GPU memory for the motion library alone (MorphMimic:
# 51–58 GB/GPU at 4096 envs, 120–130 GB host RAM); on a 16–20 GB card use the 7h or
# 40h subsets.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { sed -n '2,16p' "$0"; exit 2; }
source scripts/env.sh
RUN=$1; shift
DATASET=${1:-lafan1}; [ $# -ge 1 ] && shift
EXTRA=()
case "$DATASET" in
  lafan1) YAML="$DATA_DIR/lafan1_g1_npz50/subsets/all.yaml" ;;
  seed:*) YAML="$DATA_DIR/seed_g1_npz50/subsets/${DATASET#seed:}.yaml"
          EXTRA=(--library-dtype float16) ;;
  *) YAML="$DATASET" ;;
esac
[ -f "$YAML" ] || { echo "subset yaml not found: $YAML (run scripts/install.sh)" >&2; exit 1; }
mkdir -p logs
exec uv run python -m geomimic.scripts.train \
  --subset-yaml "$YAML" --gpu 0 \
  --num-envs "$NUM_ENVS" --imag-batch "$IMAG_BATCH" --wm-batch "$WM_BATCH" \
  --log-dir logs --run-name "$RUN" --wandb "${EXTRA[@]}" "$@"
