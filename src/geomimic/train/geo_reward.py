"""Effort prior r_geo inside MorphMimic's imagined reward, and D_act logging.

    r_geo = −w · dt · s · D_act / (m g²)      (proposal §3.5, brief §3.6)

added to the analytic tracking reward of every imagined transition (`WorldModel.reward`
is called by `_transition` with the predicted next state and the action). `dt` puts it
on the same per-step scale as MorphMimic's reward terms (each × dt). D_act is taken
from the PD torque at the predicted state (brief pitfall 4); V3 uses flat-foot contact
masks labelled on the reference of that step (pitfall 8: a mislabelled frame only
perturbs a regularizer); `s` lowers the weight on flight frames (no foot in contact).

The term changes only the policy's objective in imagination. The simulator's reward,
which MorphMimic reports as the tracking return, is untouched, so returns stay
comparable with the baseline.

Baselines for the Phase 1 Pareto (gate P1.1): variant "torque" uses
−w · dt · Σ τ² / (m g)² and "power" −w · dt · Σ |τ q̇| / (m g), from the same PD torque,
without contact projection or flight scaling (the usual hand-tuned penalties).

`weight = 0` is the logging-only mode (brief §6 step 4: log D_act on a policy before
any training change); calibrate w from the logged `geo/d_act_norm` scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from geomimic.bodies.robots import RobotGeometry, reference_contacts


@dataclass(frozen=True)
class GeoRewardCfg:
  weight: float = 0.0
  variant: Literal["v2", "v3", "torque", "power"] = "v3"
  flight_scale: float = 0.25
  dt: float = 0.02


class GeoReward:
  def __init__(self, geom: RobotGeometry, cfg: GeoRewardCfg) -> None:
    self.geom = geom
    self.cfg = cfg

  def __call__(self, next_state: Tensor, ref: Tensor, action: Tensor) -> Tensor:
    """r_geo [...] for world-model states [..., 240], references and canonical
    actions [..., 29]."""
    from morphmimic.model.state import split_state

    parts = split_state(next_state)
    if self.cfg.variant in ("torque", "power"):
      d = self.geom.baseline_effort(
        parts.joint_pos, parts.joint_vel, action, self.cfg.variant
      )
      return -self.cfg.weight * self.cfg.dt * d.to(next_state.dtype)
    contact = None
    scale = 1.0
    if self.cfg.variant == "v3":
      contact = reference_contacts(ref, self.geom.foot_sole.to(ref.dtype))
      flight = contact.sum(-1) == 0
      scale = torch.where(flight, self.cfg.flight_scale, 1.0).to(ref.dtype)
    d = self.geom.effort(parts.joint_pos, parts.joint_vel, action, contact)
    return -self.cfg.weight * self.cfg.dt * scale * d.to(next_state.dtype)


def install_geo_reward(wm, geo: GeoReward) -> None:
  """Adds r_geo to `wm.reward`. Install before the trainer compiles its learned-model
  phases (the first `train` iterations), so the compiled imagination step includes
  it. No-op for weight 0."""
  if geo.cfg.weight == 0.0:
    return
  base = wm.reward

  def reward(next_state: Tensor, ref: Tensor, action: Tensor, prev_action: Tensor):
    return base(next_state, ref, action, prev_action) + geo(next_state, ref, action)

  wm.reward = reward


def install_geo_logging(trainer, geom: RobotGeometry) -> None:
  """Adds `geo/d_act_norm` (mean) and `geo/d_act_norm_max`, and the baseline efforts
  `geo/torque_sq` and `geo/abs_power` (means), over the envs' current simulator state
  and last action to every log window (TensorBoard / W&B)."""
  base = trainer._snapshot

  def snapshot(window) -> None:
    base(window)
    robot = trainer.env.scene["robot"]
    with torch.no_grad():
      e = geom.efforts_native(
        robot.data.joint_pos.to(geom.params.kp.dtype),
        robot.data.joint_vel.to(geom.params.kp.dtype),
        trainer.env.action_manager.action.to(geom.params.kp.dtype),
      )
    window.mean("geo/d_act_norm", e["d_act_norm"].mean())
    window.max("geo/d_act_norm_max", e["d_act_norm"].max())
    window.mean("geo/torque_sq", e["torque_sq"].mean())
    window.mean("geo/abs_power", e["abs_power"].mean())

  trainer._snapshot = snapshot
