"""The official SuperMimic recipe pieces (`geomimic.train.official`)."""

import pytest
import torch
from torch import nn

from geomimic.train.official import (
  MuonAdam,
  hidden_linear_weights,
  ln_first_blocks,
  ln_first_mlp,
  uses_ln_first,
)


def test_ln_first_mlp_layout():
  net = ln_first_mlp(5, (8, 8), 3, "gelu")
  kinds = [type(m) for m in net]
  assert kinds == [nn.Linear, nn.LayerNorm, nn.GELU] * 2 + [nn.Linear]
  assert net(torch.randn(4, 5)).shape == (4, 3)


def test_blocks_patch_morphmimic_networks_and_restore():
  from morphmimic.model import nets
  from morphmimic.model.policy import Policy, PolicyCfg

  before = nets.mlp
  with ln_first_blocks():
    pol = Policy(PolicyCfg(act="gelu"))
  assert nets.mlp is before
  plain = Policy(PolicyCfg())
  assert uses_ln_first(pol.state_dict())
  assert not uses_ln_first(plain.state_dict())
  assert any(isinstance(m, nn.LayerNorm) for m in pol.modules())
  with ln_first_blocks(enabled=False):
    assert not uses_ln_first(Policy(PolicyCfg()).state_dict())


def test_hidden_linear_weights_skip_first_and_last():
  net = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 4), nn.ReLU(),
                      nn.Linear(4, 4), nn.Linear(4, 1))
  got = hidden_linear_weights(nn.ModuleList([net]))
  assert [id(p) for p in got] == [id(net[2].weight), id(net[4].weight)]


def _net():
  torch.manual_seed(0)
  return ln_first_mlp(6, (32, 32), 2, "gelu")


def test_muon_adam_trains_and_round_trips():
  net = _net()
  opt = MuonAdam(net.parameters(), hidden_linear_weights(net),
                 {"lr": 1e-2, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0,
                  "fused": None})
  assert (opt.n_muon, opt.n_adam) == (1, len(list(net.parameters())) - 1)
  x, y = torch.randn(256, 6), torch.randn(256, 2)
  losses = []
  for _ in range(60):
    opt.zero_grad()
    loss = (net(x) - y).square().mean()
    loss.backward()
    opt.step()
    losses.append(loss.item())
  assert losses[-1] < 0.7 * losses[0]
  # The trainer's LR schedule writes param_groups: both optimizers see it.
  for g in opt.param_groups:
    g["lr"] = 5e-3
  assert opt.adam.param_groups[0]["lr"] == opt.muon.param_groups[0]["lr"] == 5e-3
  assert len(opt.state) == len(list(net.parameters()))

  sd = opt.state_dict()
  net2 = _net()
  opt2 = MuonAdam(net2.parameters(), hidden_linear_weights(net2),
                  {"lr": 1e-2, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0,
                   "fused": None})
  opt2.load_state_dict(sd)
  assert opt2.muon.param_groups[0]["lr"] == 5e-3
  with pytest.raises(ValueError, match="plain Adam"):
    opt2.load_state_dict(torch.optim.Adam(net.parameters()).state_dict())
