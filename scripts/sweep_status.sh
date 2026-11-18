#!/usr/bin/env bash
# Progress of a sweep queue: state, iteration, speed, ETA and stalls per run.
#
#   bash scripts/sweep_status.sh                        # scripts/sweep_p11b.sh, once
#   bash scripts/sweep_status.sh -w 60                  # refresh every 60 s (Ctrl-C to quit)
#   bash scripts/sweep_status.sh scripts/sweep_p11.sh   # another sweep
#   tail -f logs/sweep_p11b.out                         # queue events only
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -I src/geomimic/scripts/sweep_status.py "$@"
