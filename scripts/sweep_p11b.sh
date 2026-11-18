#!/usr/bin/env bash
# Phase 1 gate P1.1, second sweep: as scripts/sweep_p11.sh but trained without
# collection action noise and with V3 weights matched to V2's cost.
#
#   nohup bash scripts/sweep_p11b.sh > logs/sweep_p11b.out 2>&1 &   # all 13 runs
#   bash scripts/sweep_p11b.sh <run name>                            # one run
#   bash scripts/sweep_status.sh -w 60                               # progress, ETA, stalls
#
# Why (docs/DECISIONS.md 2026-11-18): the policy reads its previous executed action, so
# with N(0, 0.1²) collection noise it learns to depend on that noise; evaluated
# without it, the torque/power runs at higher weights fell over (0.13–0.54 return)
# but tracked at 0.81–0.82 with the noise put back. The official SuperMimic code
# trains without it. Every run here, the w = 0 control included, uses
# `--action-noise 0`, so the first sweep's control (60p9aqpn) no longer applies.
#
# Weights cost the same mean reward as V2 at w ∈ {0.003, 0.006, 0.012} on the 100k
# control policy (D_act V2 17.6, V3 6.56, Σ τ² 0.022 m², Σ |τ q̇| 0.485 m/s):
# V3 ×2.7, torque ×800, power ×36. V2 now gets all three weights: in the first sweep
# it lowered V3's own measure more than the V3 runs did.
#
# Order: control, then the middle weight of each method, then high, then low, so a
# partial sweep already compares the methods at matched cost. ≈ 14 h per run on the
# RTX 5080, ≈ 7.5 days in all. Finished runs (logs/<run>/ckpt_120000.pt) are skipped;
# an interrupted one resumes from logs/<run>/latest.pt (logging to a new W&B run).
set -euo pipefail
cd "$(dirname "$0")/.."
export NUM_ENVS=2048 IMAG_BATCH=1536 WM_BATCH=2048
ITERS=120000
COMMON="--action-noise 0"

declare -A ARGS=(
  [g1_lafan1_nn_w0]="--geo-weight 0"
  [g1_lafan1_nn_v3_w0.008]="--geo-variant v3 --geo-weight 0.008"
  [g1_lafan1_nn_v3_w0.016]="--geo-variant v3 --geo-weight 0.016"
  [g1_lafan1_nn_v3_w0.032]="--geo-variant v3 --geo-weight 0.032"
  [g1_lafan1_nn_v2_w0.003]="--geo-variant v2 --geo-weight 0.003"
  [g1_lafan1_nn_v2_w0.006]="--geo-variant v2 --geo-weight 0.006"
  [g1_lafan1_nn_v2_w0.012]="--geo-variant v2 --geo-weight 0.012"
  [g1_lafan1_nn_torque_w2.4]="--geo-variant torque --geo-weight 2.4"
  [g1_lafan1_nn_torque_w4.8]="--geo-variant torque --geo-weight 4.8"
  [g1_lafan1_nn_torque_w9.6]="--geo-variant torque --geo-weight 9.6"
  [g1_lafan1_nn_power_w0.11]="--geo-variant power --geo-weight 0.11"
  [g1_lafan1_nn_power_w0.22]="--geo-variant power --geo-weight 0.22"
  [g1_lafan1_nn_power_w0.43]="--geo-variant power --geo-weight 0.43"
)
QUEUE=(g1_lafan1_nn_w0
       g1_lafan1_nn_v3_w0.016 g1_lafan1_nn_v2_w0.006 g1_lafan1_nn_torque_w4.8 g1_lafan1_nn_power_w0.22
       g1_lafan1_nn_v3_w0.032 g1_lafan1_nn_v2_w0.012 g1_lafan1_nn_torque_w9.6 g1_lafan1_nn_power_w0.43
       g1_lafan1_nn_v3_w0.008 g1_lafan1_nn_v2_w0.003 g1_lafan1_nn_torque_w2.4 g1_lafan1_nn_power_w0.11)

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
