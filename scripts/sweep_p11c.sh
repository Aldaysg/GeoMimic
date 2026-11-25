#!/usr/bin/env bash
# Phase 1 gate P1.1, seed replicates: the three runs the verdict rests on (control,
# V2 0.012, torque 9.6), as in scripts/sweep_p11b.sh but with --seed 1.
#
#   nohup bash scripts/sweep_p11c.sh > logs/sweep_p11c.out 2>&1 &   # all 3 runs
#   bash scripts/sweep_p11c.sh <run name>                            # one run
#   bash scripts/sweep_status.sh scripts/sweep_p11c.sh -w 60         # progress
#   SWEEP=scripts/sweep_p11c.sh NAME=p11c ALIASES=it120000 \
#     nohup bash scripts/eval_sweep.sh > logs/eval_p11c.out 2>&1 &   # evaluate (RTX 4000)
#
# Why (docs/FINDINGS.md §4): the sweep had one seed per setting. On motor electrical
# power torque 9.6 beat V2 0.012 (−24% vs −16%) and quality while alive differed by
# ≈ 1%; a second seed shows whether that ranking is above seed noise.
#
# The MorphMimic recipe of the sweep is kept on purpose (cosine LR, Adam, ELU; no
# --supermimic-official), so these runs replicate the ones they test. ≈ 14 h per run
# on the RTX 5080, ≈ 42 h in all. Finished runs (logs/<run>/ckpt_120000.pt) are
# skipped; an interrupted one resumes from logs/<run>/latest.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
export NUM_ENVS=2048 IMAG_BATCH=1536 WM_BATCH=2048
ITERS=120000
COMMON="--action-noise 0 --seed 1"

declare -A ARGS=(
  [g1_lafan1_nn_w0_s1]="--geo-weight 0"
  [g1_lafan1_nn_v2_w0.012_s1]="--geo-variant v2 --geo-weight 0.012"
  [g1_lafan1_nn_torque_w9.6_s1]="--geo-variant torque --geo-weight 9.6"
)
QUEUE=(g1_lafan1_nn_w0_s1 g1_lafan1_nn_v2_w0.012_s1 g1_lafan1_nn_torque_w9.6_s1)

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
