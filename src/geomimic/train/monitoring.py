"""Weights & Biases monitoring, checkpoint artifacts and on-demand checkpoints.

Hooks onto MorphMimic's `Trainer` (which already logs every metric to TensorBoard and,
with `cfg.wandb`, to W&B, and writes `ckpt_<it>.pt` + `latest.pt` every `ckpt_every`
iterations):

- `configure_wandb`: project / entity (MorphMimic reads them from module constants).
- `install_wandb_extras`: adds GeoMimic's settings and git commit to the W&B run
  config, and uploads each checkpoint as a W&B model artifact
  (`<run>-<robot>-ckpt`, aliases `latest`, `it<N>`, and `manual` for on-demand saves).
  Uploads run in W&B's background thread; `wandb.finish` at the end of training waits
  for them.
- `OnDemandCheckpoint`: saves a checkpoint after the current iteration when asked:
    python -m geomimic.scripts.ckpt <run_dir> [--stop]   (writes a trigger file)
    kill -USR1 <pid>  save        kill -USR2 <pid>  save and stop
  (`<run_dir>/train.pid` holds the pid). Stopping raises `StopTraining` after the
  save; MorphMimic's `train` closes its loggers on the way out.
- `resolve_resume`: `--resume wandb:<entity>/<project>/<artifact>:<alias>` downloads
  the artifact and returns the local checkpoint path.
"""

from __future__ import annotations

import os
import signal
import subprocess
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

SAVE_FILE = "SAVE_NOW"
STOP_FILE = "SAVE_AND_STOP"
PID_FILE = "train.pid"
ARTIFACT_FILE = "checkpoint.pt"


class StopTraining(Exception):
  """Raised after an on-demand save that asked to stop."""


def _key_source() -> str:
  """Where wandb takes its API key from (never the key itself)."""
  if os.environ.get("WANDB_API_KEY"):
    return "the WANDB_API_KEY environment variable (overrides `wandb login`)"
  return "~/.netrc (set by `wandb login`)"


def check_wandb_access(entity: str) -> str:
  """Fails with instructions unless the logged-in W&B account can use `entity`.
  Returns the account's username."""
  import wandb

  fix = (
    "Fix: log in with the account that owns the entity, `uv run wandb login --relogin`"
    " (and `unset WANDB_API_KEY` if it is set), or pass `--wandb-entity <entity>`."
  )
  try:
    viewer = wandb.Api(timeout=30).viewer
  except Exception as e:  # noqa: BLE001  (auth and network errors alike)
    raise SystemExit(
      f"W&B: cannot authenticate with the key from {_key_source()}: {e}\n{fix}"
    ) from e
  entities = {viewer.username, *(viewer.teams or [])}
  if entity not in entities:
    raise SystemExit(
      f"W&B: logged in as {viewer.username!r} (key from {_key_source()}), which can"
      f" use {sorted(entities)} but not entity {entity!r}.\n{fix}"
    )
  return viewer.username


def configure_wandb(project: str | None, entity: str | None) -> None:
  import morphmimic.train.trainer as mt

  if project:
    mt.WANDB_PROJECT = project
  if entity:
    mt.WANDB_ENTITY = entity


def git_commit() -> str:
  root = Path(__file__).resolve().parents[3]
  try:
    out = subprocess.run(
      ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
      capture_output=True, text=True, check=True,
    ).stdout.strip()
    dirty = subprocess.run(
      ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
      capture_output=True, text=True, check=True,
    ).stdout.strip()
    return out + ("-dirty" if dirty else "")
  except (OSError, subprocess.CalledProcessError):
    return "unknown"


def _artifact_name(trainer) -> str:
  run = trainer.run_dir.parent.name if trainer.multi else trainer.run_dir.name
  return f"{run}-{trainer.cfg.robot}-ckpt"


def install_wandb_extras(trainer, extra_config: dict[str, Any], upload: bool) -> None:
  """W&B run config extras and checkpoint artifacts; no-op without `cfg.wandb`."""
  if not trainer.cfg.wandb:
    return
  base_open = trainer._open_loggers

  def open_loggers() -> None:
    base_open()
    if trainer._wandb is not None:
      config = {
        k: asdict(v) if is_dataclass(v) else v for k, v in extra_config.items()
      }
      config["geomimic_commit"] = git_commit()
      trainer._wandb.config.update(config, allow_val_change=True)
      print(f"[geomimic] W&B run: {trainer._wandb.url}", flush=True)

  trainer._open_loggers = open_loggers
  if not upload:
    return
  base_save = trainer.save_checkpoint

  def save_checkpoint(manual: bool = False) -> Path:
    path = base_save()
    run = trainer._wandb
    if run is not None and path.exists():
      import wandb

      art = wandb.Artifact(
        _artifact_name(trainer),
        type="model",
        metadata={"iteration": trainer.it, "robot": trainer.cfg.robot, "manual": manual},
      )
      art.add_file(str(path), name=ARTIFACT_FILE)
      aliases = ["latest", f"it{trainer.it}"] + (["manual"] if manual else [])
      run.log_artifact(art, aliases=aliases)
      print(f"[geomimic] checkpoint it {trainer.it} -> W&B artifact"
            f" {art.name} ({', '.join(aliases)})", flush=True)
    return path

  trainer.save_checkpoint = save_checkpoint


class OnDemandCheckpoint:
  """Saves (and optionally stops) after the current iteration when a trigger file
  appears in the run dir or on SIGUSR1 (save) / SIGUSR2 (save and stop)."""

  def __init__(self, trainer) -> None:
    self.trainer = trainer
    self.save = False
    self.stop = False
    run_dir: Path = trainer.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in (SAVE_FILE, STOP_FILE):  # stale triggers from an earlier run
      (run_dir / name).unlink(missing_ok=True)
    (run_dir / PID_FILE).write_text(f"{os.getpid()}\n")
    signal.signal(signal.SIGUSR1, self._on_signal)
    signal.signal(signal.SIGUSR2, self._on_signal)
    base_iteration = trainer.iteration

    def iteration(*args, **kwargs):
      out = base_iteration(*args, **kwargs)
      self.poll()
      return out

    trainer.iteration = iteration

  def _on_signal(self, signum, frame) -> None:  # only set flags in a handler
    self.save = True
    self.stop |= signum == signal.SIGUSR2

  def poll(self) -> None:
    run_dir: Path = self.trainer.run_dir
    stop_file, save_file = run_dir / STOP_FILE, run_dir / SAVE_FILE
    if stop_file.exists():
      stop_file.unlink(missing_ok=True)
      self.save = self.stop = True
    if save_file.exists():
      save_file.unlink(missing_ok=True)
      self.save = True
    if not self.save:
      return
    stop, self.save, self.stop = self.stop, False, False
    save = self.trainer.save_checkpoint
    path = save(manual=True) if _accepts_manual(save) else save()
    print(f"[geomimic] on-demand checkpoint: {path}", flush=True)
    if stop:
      raise StopTraining(f"stopped on request after iteration {self.trainer.it}")

  def close(self) -> None:
    (self.trainer.run_dir / PID_FILE).unlink(missing_ok=True)


def _accepts_manual(fn) -> bool:
  import inspect

  try:
    return "manual" in inspect.signature(fn).parameters
  except (TypeError, ValueError):
    return False


def resolve_resume(spec: str | None, download_root: Path) -> str | None:
  """`wandb:<artifact path>` -> downloaded checkpoint path; anything else as is."""
  if spec is None or not spec.startswith("wandb:"):
    return spec
  import wandb

  ref = spec.removeprefix("wandb:")
  art = wandb.Api().artifact(ref, type="model")
  root = Path(art.download(root=str(download_root / art.name.replace(":", "_"))))
  path = root / ARTIFACT_FILE
  if not path.exists():
    raise FileNotFoundError(f"{spec}: artifact has no {ARTIFACT_FILE}")
  print(f"[geomimic] resuming from W&B artifact {art.name} -> {path}", flush=True)
  return str(path)
