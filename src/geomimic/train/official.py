"""The official SuperMimic training recipe on MorphMimic (docs/FINDINGS.md §5).

`HybridRobotics/supermimic` (checked 2026-11-25, commit 5fb9229) differs from
MorphMimic's trainer in three ways; `--supermimic-official` in `geomimic.scripts.train`
switches all three on:

1. Constant learning rate 2e-4 (MorphMimic: cosine to 0.03× at 250k): MorphMimic's own
   `--lr-final-frac 1` (`OFFICIAL_ARGS`).
2. MLP blocks Linear → LayerNorm → GELU in every MLP (world model dynamics and
   termination heads, policy encoders and decoder, critics), as the official
   `build_mlp`. MorphMimic builds Linear → act (→ LayerNorm only in the world model
   and critic): `ln_first_blocks()` swaps its `mlp` builder while networks are built,
   and `--act gelu` (`OFFICIAL_ARGS`) picks the activation. With FiLM (multi-robot
   decoder) the modulation comes after each hidden Linear, i.e. before its LayerNorm.
3. Muon on the hidden Linear weights (every Linear of an `nn.Sequential` except the
   first and the last), Adam on everything else, both at the same learning rate, as
   the official `build_optimizers`: `torch.optim.Muon(hidden, lr=lr,
   adjust_lr_fn="match_rms_adamw")` with its defaults (momentum 0.95, Nesterov,
   weight decay 0.1). `install_muon(trainer)` replaces each of the trainer's Adam
   optimizers by a `MuonAdam` over the same parameters with the same Adam settings
   (policy betas (0.9, 0.95), others (0.9, 0.999)).

Checkpoints of such runs need the same blocks to load: `uses_ln_first(state_dict)`
tells them apart (a parameter at Sequential index 1 is a LayerNorm only in this layout),
and the evaluator builds the policy accordingly.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

import torch
from torch import Tensor, nn

OFFICIAL_ARGS = {"--act": "gelu", "--lr-final-frac": "1.0"}

# Modules that bind MorphMimic's `mlp` by name at import.
_MLP_USERS = ("morphmimic.model.nets", "morphmimic.model.world_model", "morphmimic.model.policy")


def ln_first_mlp(
  in_dim: int, hidden: tuple[int, ...], out_dim: int, act: str = "elu",
  layer_norm: bool = False,
) -> nn.Sequential:
  """MorphMimic's `mlp` signature, official layout: (Linear → LayerNorm → act) per
  hidden width, then Linear. `layer_norm` is ignored (always on)."""
  from morphmimic.model.nets import _ACTIVATIONS

  del layer_norm
  if act not in _ACTIVATIONS:
    raise ValueError(f"Unknown activation {act!r}; expected one of {list(_ACTIVATIONS)}.")
  layers: list[nn.Module] = []
  dim = in_dim
  for width in hidden:
    layers += [nn.Linear(dim, width), nn.LayerNorm(width), _ACTIVATIONS[act]()]
    dim = width
  layers.append(nn.Linear(dim, out_dim))
  return nn.Sequential(*layers)


@contextlib.contextmanager
def ln_first_blocks(enabled: bool = True) -> Iterator[None]:
  """While active, MorphMimic networks are built with `ln_first_mlp`."""
  if not enabled:
    yield
    return
  import importlib

  mods = [importlib.import_module(m) for m in _MLP_USERS]
  saved = [m.mlp for m in mods]
  try:
    for m in mods:
      m.mlp = ln_first_mlp
    yield
  finally:
    for m, f in zip(mods, saved):
      m.mlp = f


def uses_ln_first(state_dict: Mapping[str, Tensor]) -> bool:
  """True for networks built by `ln_first_mlp`: only there does Sequential index 1
  hold parameters (a LayerNorm; MorphMimic's index 1 is the activation)."""
  return any(k.endswith(("net.1.weight", "mlp.1.weight")) for k in state_dict)


def hidden_linear_weights(module: nn.Module) -> list[Tensor]:
  """Weights of every Linear of each `nn.Sequential` in `module` except its first
  and last Linear (the official `build_optimizers` selection)."""
  out: list[Tensor] = []
  seen: set[int] = set()
  for seq in module.modules():
    if not isinstance(seq, nn.Sequential):
      continue
    for lin in [m for m in seq if isinstance(m, nn.Linear)][1:-1]:
      if id(lin.weight) not in seen:
        seen.add(id(lin.weight))
        out.append(lin.weight)
  return out


class MuonAdam:
  """Muon on `hidden`, Adam on the rest of `params`, stepped together; enough of the
  `torch.optim.Optimizer` interface for MorphMimic's trainer (zero_grad, step,
  param_groups for the LR schedule, state for `_keep_fused`, state_dict)."""

  def __init__(self, params: Iterable[Tensor], hidden: Iterable[Tensor], adam_kwargs: dict[str, Any]):
    params = list(params)
    ids = {id(p) for p in params}
    hidden = [p for p in hidden if id(p) in ids]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for p in params if id(p) not in hidden_ids]
    if not hidden:
      raise ValueError("no hidden Linear weights among the optimizer's parameters")
    self.adam = torch.optim.Adam(rest, **adam_kwargs)
    self.muon = torch.optim.Muon(hidden, lr=adam_kwargs["lr"], adjust_lr_fn="match_rms_adamw")
    self.n_muon, self.n_adam = len(hidden), len(rest)

  @property
  def param_groups(self) -> list[dict[str, Any]]:
    return self.adam.param_groups + self.muon.param_groups

  @property
  def state(self) -> dict[Tensor, dict[str, Any]]:
    return {**self.adam.state, **self.muon.state}

  def zero_grad(self, set_to_none: bool = True) -> None:
    self.adam.zero_grad(set_to_none=set_to_none)
    self.muon.zero_grad(set_to_none=set_to_none)

  def step(self, closure=None) -> None:
    assert closure is None
    self.adam.step()
    self.muon.step()

  def state_dict(self) -> dict[str, Any]:
    return {"muon_adam": True, "adam": self.adam.state_dict(), "muon": self.muon.state_dict()}

  def load_state_dict(self, sd: Mapping[str, Any]) -> None:
    if not sd.get("muon_adam"):
      raise ValueError(
        "checkpoint optimizer state is plain Adam (MorphMimic recipe); resume it "
        "without --supermimic-official"
      )
    self.adam.load_state_dict(sd["adam"])
    self.muon.load_state_dict(sd["muon"])


def _adam_kwargs(opt: torch.optim.Optimizer) -> dict[str, Any]:
  g = opt.param_groups[0]
  return {"lr": g["lr"], "betas": g["betas"], "eps": g["eps"],
          "weight_decay": g["weight_decay"], "fused": g.get("fused")}


def install_muon(trainer) -> dict[str, tuple[int, int]]:
  """Replaces the trainer's Adam optimizers by `MuonAdam` (before `trainer.load`).
  Returns {name: (Muon tensors, Adam tensors)}."""
  pairs = [("wm_opt", trainer.wm), ("policy_opt", trainer.policy), ("critic_opt", trainer.critic)]
  if trainer.kp_opt is not None:
    pairs += [("kp_opt", trainer.policy), ("critic_kp_opt", trainer.critic_kp)]
  new: dict[int, MuonAdam] = {}
  report = {}
  for name, module in pairs:
    old = getattr(trainer, name)
    params = [p for g in old.param_groups for p in g["params"]]
    opt = MuonAdam(params, hidden_linear_weights(module), _adam_kwargs(old))
    setattr(trainer, name, opt)
    new[id(old)] = opt
    report[name] = (opt.n_muon, opt.n_adam)
  trainer._base_lr = [(new.get(id(o), o), lr) for o, lr in trainer._base_lr]
  return report
