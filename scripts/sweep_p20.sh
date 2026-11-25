#!/usr/bin/env bash
# Phase 2 baseline: the G1 LAFAN1 control (w = 0) trained with the official SuperMimic
# recipe (--supermimic-official: constant LR, Linear→LayerNorm→GELU blocks, Muon on
# hidden Linear weights; docs/FINDINGS.md §5).
#
#   nohup bash scripts/sweep_p20.sh > logs/sweep_p20.out 2>&1 &     # run it
#   bash scripts/sweep_status.sh scripts/sweep_p20.sh -w 60          # progress
#   SWEEP=scripts/sweep_p20.sh NAME=p20 ALIASES="it120000 it100000" \
#     nohup bash scripts/eval_sweep.sh > logs/eval_p20.out 2>&1 &    # evaluate (RTX 4000)
#
# Compared with g1_lafan1_nn_w0 (same data, envs, 120k iterations, no action noise,
# MorphMimic recipe: 0.847 return, 0% failed at 120k). It becomes the Phase 2 baseline
# if it is not worse than that; r_geo stays off (w = 0) from here on (FINDINGS §4).
# Run it before scripts/sweep_p11c.sh (the seed replicates keep the old recipe and do
# not depend on it). ≈ 14 h on the RTX 5080 at the old recipe's speed (Muon's cost per
# step at full batch size is not measured yet; check it/s in the first hour).
set -euo pipefail
cd "$(dirname "$0")/.."
export NUM_ENVS=2048 IMAG_BATCH=1536 WM_BATCH=2048
ITERS=120000
COMMON="--action-noise 0 --supermimic-official"

declare -A ARGS=(
  [g1_lafan1_official_w0]="--geo-weight 0"
)
QUEUE=(g1_lafan1_official_w0)

if [ $# -eq 0 ]; then
  RUNS=("${QUEUE[@]}")
else
  [ -n "${ARGS[$1]:-}" ] || { echo "unknown run $1 (runs: ${QUEUE[*]})" >&2; exit 2; }
  RUNS=("$1")
fi

for run in "${RUNS[@]}"; do
  if [ -f "logs/$run/ckpt_$ITERS.pt" ]; then
    echo "[sweep] $run: done, skipping"; continue
  fi
  resume=()
  if [ -f "logs/$run/latest.pt" ]; then
    resume=(--resume "logs/$run/latest.pt")
  fi
  echo "[sweep] $run: $COMMON ${ARGS[$run]} ($(date))"
  # shellcheck disable=SC2086
  bash scripts/train_new.sh "$run" lafan1 --iterations "$ITERS" $COMMON ${ARGS[$run]} \
    "${resume[@]}" > "logs/$run.out" 2>&1 || {
    echo "[sweep] $run failed, see logs/$run.out"; exit 1; }
done
echo "[sweep] finished ($(date))"
