"""Ask a running `geomimic.scripts.train` to save a checkpoint now.

  python -m geomimic.scripts.ckpt logs/<run_name>          # save after this iteration
  python -m geomimic.scripts.ckpt logs/<run_name> --stop   # save, then stop cleanly

Writes a trigger file in the run dir; the trainer checks it after every iteration
and, with --wandb, also uploads the checkpoint as a W&B artifact (alias `manual`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from geomimic.train.monitoring import PID_FILE, SAVE_FILE, STOP_FILE


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("run_dir", type=Path)
  ap.add_argument("--stop", action="store_true", help="save, then stop training")
  args = ap.parse_args()
  pid_file = args.run_dir / PID_FILE
  if not pid_file.exists():
    print(f"no running training found ({pid_file} missing)", file=sys.stderr)
    return 1
  pid = int(pid_file.read_text())
  try:
    os.kill(pid, 0)
  except ProcessLookupError:
    print(f"training process {pid} is not running", file=sys.stderr)
    return 1
  (args.run_dir / (STOP_FILE if args.stop else SAVE_FILE)).touch()
  what = "save and stop" if args.stop else "save"
  print(f"requested {what} from process {pid}; it acts after the current iteration")
  return 0


if __name__ == "__main__":
  sys.exit(main())
