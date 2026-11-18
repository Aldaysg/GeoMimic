"""Progress of a sweep queue (scripts/sweep_p11b.sh and alike), read from its logs.

  bash scripts/sweep_status.sh                        # scripts/sweep_p11b.sh, once
  bash scripts/sweep_status.sh -w 60                  # refresh every 60 s
  bash scripts/sweep_status.sh scripts/sweep_p11.sh   # another sweep

For each queued run: state, iteration, speed, ETA, training return and failures, and
the age of its last log line. A run whose log has not moved for --stall-min minutes
while the sweep is alive is flagged STALLED (MorphMimic prints every 50 iterations,
≈ 20 s at 2.5 it/s; compile and warm-up take a few minutes). Reads only files and
`ps`; it never touches the training processes.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

IT_RE = re.compile(r"^\[morphmimic\] it (\d+) \| ([\d.]+) it/s")
NRET_RE = re.compile(r"nret ([\d.]+)")
FAIL_RE = re.compile(r" fail (\d+)")
NONFINITE_RE = re.compile(r"nonfinite wm/pol/critic (\d+)/(\d+)/(\d+)")


@dataclass
class Run:
  name: str
  state: str = "pending"
  it: int = 0
  its: float = 0.0
  nret: float | None = None
  fail: int | None = None
  age: float | None = None
  note: str = ""


def parse_sweep(path: Path) -> tuple[list[str], int]:
  text = path.read_text()
  m = re.search(r"^QUEUE=\((.*?)\)", text, re.DOTALL | re.MULTILINE)
  if not m:
    sys.exit(f"no QUEUE=(...) in {path}")
  queue = m.group(1).split()
  m = re.search(r"^ITERS=(\d+)", text, re.MULTILINE)
  return queue, int(m.group(1)) if m else 0


def sweep_alive(script: Path) -> bool:
  out = subprocess.run(["ps", "-eo", "args"], check=False, capture_output=True, text=True).stdout
  return any(script.name in line and "sweep_status" not in line for line in out.splitlines())


def tail_lines(path: Path, nbytes: int = 200_000) -> list[str]:
  with path.open("rb") as f:
    f.seek(0, 2)
    f.seek(max(0, f.tell() - nbytes))
    return f.read().decode(errors="replace").splitlines()


def read_run(name: str, iters: int, logs: Path, sweep_out: str) -> Run:
  r = Run(name)
  log = logs / f"{name}.out"
  if (logs / name / f"ckpt_{iters}.pt").exists() or f"[sweep] {name}: done" in sweep_out:
    r.state = "done"
  if f"[sweep] {name} failed" in sweep_out:
    r.state = "FAILED"
  if not log.exists():
    return r
  r.age = time.time() - log.stat().st_mtime
  lines = tail_lines(log)
  for line in reversed(lines):
    m = IT_RE.match(line)
    if m:
      r.it, r.its = int(m.group(1)), float(m.group(2))
      if (n := NRET_RE.search(line)):
        r.nret = float(n.group(1))
      if (n := FAIL_RE.search(line)):
        r.fail = int(n.group(1))
      if (n := NONFINITE_RE.search(line)) and any(int(g) for g in n.groups()):
        r.note = f"nonfinite {'/'.join(n.groups())}"
      break
  if r.it >= iters and r.state == "pending":
    r.state = "done"
  if r.state == "pending":
    r.state = "started"  # log exists, not finished; running / stalled / stopped decided below
  if any(l.startswith("Traceback") for l in lines[-200:]):
    r.note = "Traceback in log"
  return r


def fmt_dur(s: float | None) -> str:
  if s is None:
    return "—"
  s = int(s)
  d, s = divmod(s, 86400)
  h, s = divmod(s, 3600)
  m, s = divmod(s, 60)
  if d:
    return f"{d}d{h:02d}h"
  if h:
    return f"{h}h{m:02d}m"
  return f"{m}m{s:02d}s"


def report(script: Path, logs: Path, stall_min: float) -> str:
  queue, iters = parse_sweep(script)
  sweep_log = logs / f"{script.stem}.out"
  sweep_out = sweep_log.read_text(errors="replace") if sweep_log.exists() else ""
  alive = sweep_alive(script)
  runs = [read_run(n, iters, logs, sweep_out) for n in queue]

  # The sweep runs one queued run at a time: the first unfinished run with a log is
  # the active one; an earlier unfinished run was interrupted.
  active = next((r for r in runs if r.state == "started"), None)
  for r in runs:
    if r.state != "started":
      continue
    if r is active and alive:
      r.state = "STALLED" if r.age is not None and r.age > stall_min * 60 else "running"
    else:
      r.state = "stopped"

  speeds = [r.its for r in runs if r.its > 0 and r.state in ("running", "STALLED", "done")]
  ref_its = (active.its if active and active.its > 0 else None) or (
    sorted(speeds)[len(speeds) // 2] if speeds else None)
  remaining = sum(iters - r.it for r in runs if r.state != "done")
  done = sum(r.state == "done" for r in runs)

  head = (f"{script.name}: {done}/{len(runs)} runs done, sweep process "
          f"{'running' if alive else 'NOT running'}, {iters // 1000}k iterations per run")
  if ref_its:
    head += f", ETA all ≈ {fmt_dur(remaining / ref_its)} at {ref_its:.2f} it/s"
  header = (f"{'run':28s} {'state':8s} {'iteration':>15s} {'it/s':>5s} {'ETA':>7s} "
            f"{'nret':>6s} {'fail':>5s} {'log age':>8s}  note")
  rows = [header]
  for r in runs:
    eta = (iters - r.it) / r.its if r.state in ("running", "STALLED") and r.its else None
    it = f"{r.it:>6d} ({100 * r.it / iters:3.0f}%)" if r.it else ""
    rows.append(
      f"{r.name:28s} {r.state:8s} {it:>15s} {f'{r.its:.2f}' if r.its else '':>5s} "
      f"{fmt_dur(eta) if eta else '':>7s} {f'{r.nret:.3f}' if r.nret is not None else '':>6s} "
      f"{r.fail if r.fail is not None else '':>5} {fmt_dur(r.age) if r.age is not None else '':>8s}  {r.note}")
  out = [head, *rows]
  if active and active.state in ("running", "STALLED"):
    log = logs / f"{active.name}.out"
    last = next((l for l in reversed(tail_lines(log, 20_000)) if l.strip()), "")
    out += ["", f"last line of logs/{active.name}.out:", f"  {last[:200]}"]
  if not alive and done < len(runs):
    tail = [l for l in sweep_out.splitlines() if l.strip()][-1:]
    out += ["", f"sweep is not running; last line of {sweep_log}: {tail[0] if tail else '(no log)'}"]
  return "\n".join(out)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("script", nargs="?", default="scripts/sweep_p11b.sh")
  ap.add_argument("-w", "--watch", type=float, default=0, help="refresh every N seconds")
  ap.add_argument("--logs", default="logs")
  ap.add_argument("--stall-min", type=float, default=15, help="minutes without log output = stalled")
  args = ap.parse_args()
  script, logs = Path(args.script), Path(args.logs)
  if not args.watch:
    print(report(script, logs, args.stall_min))
    return
  try:
    while True:
      text = report(script, logs, args.stall_min)
      print("\033[2J\033[H" + time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + text, flush=True)
      time.sleep(args.watch)
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
