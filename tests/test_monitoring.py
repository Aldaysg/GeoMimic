"""On-demand checkpoint triggers (no simulator, no W&B)."""

from __future__ import annotations

import os
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest

from geomimic.train.monitoring import (
  PID_FILE,
  SAVE_FILE,
  STOP_FILE,
  OnDemandCheckpoint,
  StopTraining,
)


class FakeTrainer:
  def __init__(self, run_dir: Path) -> None:
    self.run_dir = run_dir
    self.it = 0
    self.saved: list[tuple[int, bool]] = []
    self.cfg = SimpleNamespace(wandb=False, robot="g1")

  def iteration(self) -> dict:
    self.it += 1
    return {}

  def save_checkpoint(self, manual: bool = False) -> Path:
    self.saved.append((self.it, manual))
    return self.run_dir / f"ckpt_{self.it}.pt"


@pytest.fixture
def setup(tmp_path):
  old = signal.getsignal(signal.SIGUSR1), signal.getsignal(signal.SIGUSR2)
  trainer = FakeTrainer(tmp_path)
  od = OnDemandCheckpoint(trainer)
  yield trainer, od
  od.close()
  signal.signal(signal.SIGUSR1, old[0])
  signal.signal(signal.SIGUSR2, old[1])


def test_trigger_file_saves_once(setup):
  trainer, od = setup
  assert int((trainer.run_dir / PID_FILE).read_text()) == os.getpid()
  trainer.iteration()
  assert trainer.saved == []
  (trainer.run_dir / SAVE_FILE).touch()
  trainer.iteration()
  trainer.iteration()
  assert trainer.saved == [(2, True)]
  assert not (trainer.run_dir / SAVE_FILE).exists()


def test_stop_file_saves_then_stops(setup):
  trainer, _ = setup
  (trainer.run_dir / STOP_FILE).touch()
  with pytest.raises(StopTraining):
    trainer.iteration()
  assert trainer.saved == [(1, True)]


def test_signals(setup):
  trainer, _ = setup
  os.kill(os.getpid(), signal.SIGUSR1)
  trainer.iteration()
  assert trainer.saved == [(1, True)]
  os.kill(os.getpid(), signal.SIGUSR2)
  with pytest.raises(StopTraining):
    trainer.iteration()
  assert trainer.saved == [(1, True), (2, True)]


def test_close_removes_pid(tmp_path):
  trainer = FakeTrainer(tmp_path)
  od = OnDemandCheckpoint(trainer)
  od.close()
  assert not (tmp_path / PID_FILE).exists()
