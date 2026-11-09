#!/usr/bin/env bash
# Phase 1 gate P1.1: effort prior vs hand-tuned penalties on G1 LAFAN1.
#
#   nohup bash scripts/sweep_p11.sh > logs/sweep_p11.out 2>&1 &   # all 10 runs
#   bash scripts/sweep_p11.sh <run name>                           # one run
#
# Meant for the training machine (RTX 5080, ≈ 11.5 h per run, ≈ 5 days in all); the
# workstation evaluates finished checkpoints from W&B meanwhile. Order: the middle
# weight of each method first, then the high, then the low weights, then V2, so a
# partial sweep already compares the methods at matched cost. Runs are 120k iterations with the baseline's learning-rate schedule
# (lr_decay_iters 250k), so the w=0 baseline (run 60p9aqpn) at it 100k/120k is the
# control: it peaked there (deterministic eval return 0.838, 0.5% failed episodes)
# and degraded after 200k (0.716 / 26% at 320k), docs/DECISIONS.md 2026-11-09.
# Every run uses the same batch as the control (2048 envs, 1536 imagined rollouts,
# WM batch 2048).
#
# Weights: r_geo = −w · dt · D_act/(m g²) with w ∈ {0.003, 0.006, 0.012}. The torque
# (Σ τ²/(m g)²) and power (Σ |τ q̇|/(m g)) baselines get weights that cost the same
# mean reward as V2 at that w on the baseline policy at it 100k
# (D_act 17.6, Σ τ² 0.022 m², Σ |τ q̇| 0.485 m/s): ×800 and ×36.
# A run that already has logs/<run>/ckpt_120000.pt is skipped; an interrupted one
# resumes from logs/<run>/latest.pt (logging to a new W&B run).
set -euo pipefail
cd "$(dirname "$0")/.."
export NUM_ENVS=2048 IMAG_BATCH=1536 WM_BATCH=2048
ITERS=120000

declare -A ARGS=(
  [g1_lafan1_v3_w0.003]="--geo-variant v3 --geo-weight 0.003"
  [g1_lafan1_v3_w0.006]="--geo-variant v3 --geo-weight 0.006"
  [g1_lafan1_v3_w0.012]="--geo-variant v3 --geo-weight 0.012"
  [g1_lafan1_v2_w0.006]="--geo-variant v2 --geo-weight 0.006"
  [g1_lafan1_torque_w2.4]="--geo-variant torque --geo-weight 2.4"
  [g1_lafan1_torque_w4.8]="--geo-variant torque --geo-weight 4.8"
  [g1_lafan1_torque_w9.6]="--geo-variant torque --geo-weight 9.6"
  [g1_lafan1_power_w0.11]="--geo-variant power --geo-weight 0.11"
  [g1_lafan1_power_w0.22]="--geo-variant power --geo-weight 0.22"
  [g1_lafan1_power_w0.43]="--geo-variant power --geo-weight 0.43"
)
QUEUE=(g1_lafan1_v3_w0.006 g1_lafan1_torque_w4.8 g1_lafan1_power_w0.22
       g1_lafan1_v3_w0.012 g1_lafan1_torque_w9.6 g1_lafan1_power_w0.43
       g1_lafan1_v3_w0.003 g1_lafan1_torque_w2.4 g1_lafan1_power_w0.11
       g1_lafan1_v2_w0.006)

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
  echo "[sweep] $run: ${ARGS[$run]} ($(date))"
  # shellcheck disable=SC2086
  bash scripts/train_new.sh "$run" lafan1 --iterations "$ITERS" ${ARGS[$run]} \
    "${resume[@]}" > "logs/$run.out" 2>&1 || {
    echo "[sweep] $run failed, see logs/$run.out"; exit 1; }
done
echo "[sweep] finished ($(date))"
