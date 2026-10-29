#!/usr/bin/env bash
# Measure peak GPU memory and host RAM of a short run that reaches the policy phase
# (where memory peaks), for the batch preset of this GPU or the given sizes.
#
#   bash scripts/mem_probe.sh [NUM_ENVS IMAG_BATCH WM_BATCH] [dataset]
#
# dataset as in train_new.sh (default lafan1). Takes a few minutes (compilation);
# no W&B logging. Keep the GPU peak about 1.5 GB under the card's total.
set -u
cd "$(dirname "$0")/.."
[ $# -ge 3 ] && export NUM_ENVS=$1 IMAG_BATCH=$2 WM_BATCH=$3 && shift 3
source scripts/env.sh
DATASET=${1:-lafan1}
case "$DATASET" in
  lafan1) YAML="$DATA_DIR/lafan1_g1_npz50/subsets/all.yaml"; EXTRA=() ;;
  seed:*) YAML="$DATA_DIR/seed_g1_npz50/subsets/${DATASET#seed:}.yaml"
          EXTRA=(--library-dtype float16) ;;
  *) YAML="$DATASET"; EXTRA=() ;;
esac
RUN=memprobe_${NUM_ENVS}_${IMAG_BATCH}
mkdir -p logs
uv run python -m geomimic.scripts.train --subset-yaml "$YAML" --gpu 0 \
  --num-envs "$NUM_ENVS" --imag-batch "$IMAG_BATCH" --wm-batch "$WM_BATCH" \
  --iterations 60 --warmup-env-steps 20 --wm-only-iters 20 --log-every 10 \
  --ckpt-every 100000 --log-dir logs --run-name "$RUN" --geo-weight 0.05 \
  "${EXTRA[@]}" > "logs/$RUN.out" 2>&1 &
PID=$!
gpu=0; rss=0
while kill -0 $PID 2>/dev/null; do
  g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "$g" -gt "$gpu" ] && gpu=$g
  r=$(ps -o rss= --ppid $PID -p $PID 2>/dev/null | awk '{s+=$1} END {print int(s/1024)}')
  for c in $(pgrep -P $PID); do
    r=$((r + $(ps -o rss= --ppid "$c" 2>/dev/null | awk '{s+=$1} END {print int(s/1024)}')))
  done
  [ "${r:-0}" -gt "$rss" ] && rss=$r
  sleep 2
done
wait $PID; code=$?
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "envs=$NUM_ENVS imag=$IMAG_BATCH wm=$WM_BATCH exit=$code"
echo "peak GPU ${gpu} / ${total} MiB, peak host RSS ${rss} MiB"
grep -E "out of memory|Traceback" "logs/$RUN.out" | head -2
[ $code -eq 0 ] && echo "OK" || echo "FAILED: see logs/$RUN.out (try smaller IMAG_BATCH)"
