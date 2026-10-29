#!/usr/bin/env bash
# Continue the interrupted G1 LAFAN1 baseline (effort logged only, weight 0) from its
# latest W&B checkpoint, logging into the same W&B run (dvm9vuwm) and uploading new
# checkpoints to the same artifact. Batch sizes follow this GPU (scripts/env.sh);
# MorphMimic warns that they differ from the checkpoint's and continues.
# A resumed run takes its settings from this command line, not the checkpoint, so
# these flags repeat the original run's (all other settings were MorphMimic defaults).
#
#   bash scripts/resume_baseline.sh [extra train flags]
#   nohup bash scripts/resume_baseline.sh > logs/g1_lafan1_baseline_w0_resume.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
RUN=g1_lafan1_baseline_w0
mkdir -p logs
exec uv run python -m geomimic.scripts.train \
  --subset-yaml "$DATA_DIR/lafan1_g1_npz50/subsets/all.yaml" --gpu 0 \
  --num-envs "$NUM_ENVS" --imag-batch "$IMAG_BATCH" --wm-batch "$WM_BATCH" \
  --log-dir logs --run-name "$RUN" --geo-weight 0 --wandb \
  --resume "wandb:aldaysg-unam/geomimic/${RUN}-g1-ckpt:latest" \
  --wandb-run-id dvm9vuwm "$@"
