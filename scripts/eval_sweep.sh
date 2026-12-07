#!/usr/bin/env bash
# Evaluate every run of a sweep queue from its W&B checkpoints; resumable.
#
#   nohup bash scripts/eval_sweep.sh > logs/eval_p11b.out 2>&1 &   # start or resume
#   bash scripts/eval_sweep.sh --stop                              # stop (resume later)
#   bash scripts/eval_sweep.sh --status                            # done / to do
#
# Settings (environment): SWEEP=scripts/sweep_p11b.sh, ALIASES="it120000 it100000"
# (all runs at the first alias, then at the next), REPEATS=2, NAME=p11b (results in
# eval/$NAME/<run>_<alias>_clean, logs in logs/eval_$NAME/).
#
# Resume: an evaluation whose log already holds its result line is skipped, so a
# stopped or crashed queue restarts at the first unfinished one (that one starts
# over; each takes ≈ 7 min on the RTX 4000 Ada). A failed evaluation (e.g. a broken
# W&B download) is retried once, then skipped and reported. --stop kills the whole
# process group, the evaluator included.
set -uo pipefail
cd "$(dirname "$0")/.."
SWEEP=${SWEEP:-scripts/sweep_p11b.sh}
ALIASES=(${ALIASES:-it120000 it100000})
REPEATS=${REPEATS:-2}
NAME=${NAME:-p11b}
LOGS=logs/eval_$NAME
PIDFILE=$LOGS/queue.pid
mkdir -p "$LOGS"

QUEUE=($(awk '/^QUEUE=\(/{on=1} on{print} on&&/\)/{exit}' "$SWEEP" | tr -d '()' | sed 's/^QUEUE=//'))
[ ${#QUEUE[@]} -gt 0 ] || { echo "no QUEUE=(...) in $SWEEP" >&2; exit 2; }

result() {  # log → result line, empty if unfinished
  [ -f "$1" ] && grep -m1 '^lafan1_g1_npz50' "$1" | cut -d'|' -f2-; }

case "${1:-}" in
  --stop)
    [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null \
      || { echo "no evaluation queue running"; exit 0; }
    kill -- -"$(cat "$PIDFILE")" && rm -f "$PIDFILE" && echo "stopped; resume with the same command"
    exit 0 ;;
  --status)
    todo=0
    for a in "${ALIASES[@]}"; do for r in "${QUEUE[@]}"; do
      n=${r#g1_lafan1_}_${a}_clean; res=$(result "$LOGS/$n.log")
      [ -n "$res" ] && echo "done  $n $res" || { echo "todo  $n"; todo=$((todo + 1)); }
    done; done
    running=no; [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null && running=yes
    echo "$todo to do; queue running: $running"
    exit 0 ;;
esac

# Run in our own process group so --stop takes the evaluator down with the queue.
if [ "$(ps -o pgid= $$ | tr -d ' ')" != "$$" ]; then
  exec setsid bash "$0" "$@"
fi
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "queue already running (pid $(cat "$PIDFILE"))" >&2; exit 1
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT

failed=()
for a in "${ALIASES[@]}"; do
  for r in "${QUEUE[@]}"; do
    n=${r#g1_lafan1_}_${a}_clean
    [ -n "$(result "$LOGS/$n.log")" ] && continue
    for try in 1 2; do
      echo "[eval] $n (try $try, $(date '+%F %T'))"
      bash scripts/evaluate.sh "wandb:aldaysg-unam/geomimic/$r-g1-ckpt:$a" lafan1 \
        --repeats "$REPEATS" --out-dir "eval/$NAME/$n" > "$LOGS/$n.log" 2>&1
      res=$(result "$LOGS/$n.log")
      [ -n "$res" ] && { echo "$n $res"; break; }
      echo "[eval] $n failed: $(grep -v '^\[eval\]' "$LOGS/$n.log" | tail -1)"
      [ $try = 2 ] && failed+=("$n")
    done
  done
done
echo "[eval] finished ($(date '+%F %T'))${failed:+; failed: ${failed[*]}}"
