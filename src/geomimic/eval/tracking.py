"""Deterministic full-clip tracking evaluation (SuperMimic App. F).

Every clip of a subset is played once from its first frame with the deterministic
policy (no action noise) in MorphMimic's eval env: no domain randomization, no
observation or start-state noise, floor friction 1.0, no actuator delay, no time
limit. An episode ends at the clip's last frame (completed) or at a termination
(failed). Envs pick up the next clip as soon as they finish, so long clips do not
hold up a wave.

`action_noise` > 0 adds N(0, σ²) to every executed action, as MorphMimic's collector
does in training (a diagnostic: a policy that does better with it than without has
learned to rely on the noise it reads back through its previous-action input).

`repeats` plays every clip that many times: the GPU simulation is not bit-reproducible
(contact solver reductions), so a marginal clip can fail in one run and finish in
another; failure rates over repeats are the robust statistic.

Per episode: `steps` rewarded transitions, `clip_steps` = clip frames − 1, `completed`,
`return_norm` = Σr / (R_MAX · clip_steps) (an early failure scores low: the paper's
normalized return), `step_quality` = Σr / (R_MAX · steps) (tracking quality while
alive), and the episode means of the effort measures: `d_act_norm` = D_act/(m g²) (V2),
`d_act_v3` (V3, flat-foot constraints on the feet in contact: sole within 3 cm of the
ground and slower than 0.3 m/s, the reference labeller's rule on the simulated feet),
and the baseline penalties `torque_sq` = Σ τ²/(m g)² and `abs_power` = Σ |τ q̇|/(m g).

Per joint (`EvalResult.joints`, one row per actuated joint, means over every alive step
of every episode, SI units): `tau_sq` τ², `pos_power` / `neg_power` the positive and
negative parts of τ q̇, `v2` the joint's share τ_j (M⁻¹τ)_j of V2 D_act, and `tau_max`.
Copper loss is c_j τ_j², so motor electrical energy for any per-joint constants c_j is
Σ_j (c_j tau_sq + pos_power) without re-running the evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_EFFORTS = ("d_act_norm", "d_act_v3", "torque_sq", "abs_power")
_JOINT = ("tau_sq", "pos_power", "neg_power", "v2")


@dataclass
class EvalResult:
  clips: pd.DataFrame
  summary: dict[str, float]
  joints: pd.DataFrame


def _policy_from_checkpoint(ckpt: dict, device: str):
  from morphmimic.constants import GOAL_DIM, PROPRIO_DIM
  from morphmimic.model.policy import Policy, PolicyCfg
  from morphmimic.train.normalizers import RunningNormalizer

  from geomimic.train.official import ln_first_blocks, uses_ln_first

  cfg = ckpt["cfg"]
  pol_sd = ckpt["policy"]
  morph_key = next((k for k in pol_sd if k.endswith("morph_actor")), None)
  morph_dim = pol_sd[morph_key].numel() if morph_key else 0
  with ln_first_blocks(uses_ln_first(pol_sd)):
    policy = Policy(
      PolicyCfg(
        enc_hidden=cfg["policy_hidden"],
        dec_hidden=cfg["policy_hidden"],
        act=cfg["act"],
        hist_len=cfg["hist_len"],
        keypoint=cfg["kp_interface"],
        bf16=cfg["bf16"],
        morph_dim=morph_dim,
        film=bool(cfg.get("decoder_film")),
      )
    ).to(device)
  policy.load_state_dict(pol_sd)
  obs_norm = RunningNormalizer(PROPRIO_DIM).to(device)
  goal_norm = RunningNormalizer(GOAL_DIM).to(device)
  obs_norm.load_state_dict(ckpt["obs_norm"])
  goal_norm.load_state_dict(ckpt["goal_norm"])
  for m in (policy, obs_norm, goal_norm):
    m.eval()
  return policy, obs_norm, goal_norm


@torch.no_grad()
def evaluate(
  checkpoint: str | Path,
  subset_yaml: str,
  num_envs: int = 1024,
  device: str = "cuda:0",
  max_clips: int | None = None,
  repeats: int = 1,
  progress: bool = True,
  action_noise: float = 0.0,
) -> EvalResult:
  from morphmimic.constants import R_MAX
  from morphmimic.data.manifest import load_subset
  from morphmimic.env.env_cfg import COMMAND_NAME, morphmimic_env_cfg
  from morphmimic.env.morphmimic_env import MorphMimicEnv
  from morphmimic.train.imagination import act
  from morphmimic.train.obs_history import ObsHistory

  from geomimic.bodies.robots import RobotGeometry, sim_foot_contacts

  ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
  cfg = ckpt["cfg"]
  robot = cfg["robot"]
  policy, obs_norm, goal_norm = _policy_from_checkpoint(ckpt, device)

  root = str(_subset_root(subset_yaml)) + "/"
  clips = [c.removeprefix(root) for c in load_subset(subset_yaml)]
  n_clips = len(clips) if max_clips is None else min(max_clips, len(clips))
  # Episode queue: every clip `repeats` times, the repeats of a clip adjacent so they
  # run side by side (the sim is not bit-reproducible on GPU; repeats measure that).
  job_clip = torch.arange(n_clips).repeat_interleave(repeats)
  job_rep = torch.arange(repeats).repeat(n_clips)
  n_jobs = job_clip.numel()
  num_envs = min(num_envs, n_jobs)
  env_cfg = morphmimic_env_cfg(
    robot,
    subset_yaml=subset_yaml,
    num_envs=num_envs,
    eval=True,
    actuator_delay=False,
    goal_anchor=cfg.get("goal_anchor", "reference"),
  )
  env = MorphMimicEnv(env_cfg, device=device)
  try:
    command = env.command_manager.get_term(COMMAND_NAME)
    lib = command.library
    geom = RobotGeometry.from_registry(robot, device=device)

    # Clip i of the subset is library clip i (the library keeps the subset order).
    job_clip, job_rep = job_clip.to(device), job_rep.to(device)
    next_job = num_envs
    env_job = torch.arange(num_envs, device=device)
    env_clip = job_clip[env_job]
    command.assign_clips(torch.arange(num_envs, device=device), env_clip)
    obs, _ = env.reset()
    hist = ObsHistory(num_envs, cfg["hist_len"], obs["policy"].shape[-1], device)
    hist.reset(None, obs["policy"])
    active = torch.ones(num_envs, dtype=torch.bool, device=device)
    ep_ret = torch.zeros(num_envs, device=device)
    ep_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    ep_eff = {k: torch.zeros(num_envs, device=device) for k in _EFFORTS}
    joint_sum = {k: torch.zeros(geom.topo.nact, dtype=torch.float64, device=device)
                 for k in _JOINT}
    alive_steps = 0
    rows: list[dict] = []
    robot_data = env.scene["robot"].data
    feet = [geom.model.body(int(b)).name for b in geom.foot_bodies]
    foot_ids = env.scene["robot"].find_bodies(feet, preserve_order=True)[0]
    total_steps = int((lib.clip_len[:n_clips] - 1).sum()) * repeats
    done_steps = 0
    t_report = 0

    while active.any():
      action = act(policy, obs_norm, goal_norm, hist.flat(), obs["goal"])
      if action_noise > 0:
        action = action + torch.randn_like(action) * action_noise
      next_obs, reward, terminated, truncated, _ = env.step(action)
      reward, terminated = reward.clone(), terminated.clone()
      timeout = truncated & ~terminated
      contact = sim_foot_contacts(
        robot_data.body_link_pos_w[:, foot_ids].float(),
        robot_data.body_link_lin_vel_w[:, foot_ids].float(),
        geom.foot_sole.float(),
      )
      eff = geom.efforts_native(
        robot_data.joint_pos.float(), robot_data.joint_vel.float(), action.float(),
        contact, per_joint=True,
      )
      ep_ret += reward * active
      for k in _EFFORTS:
        ep_eff[k] += eff[k] * active
      for k in _JOINT:
        joint_sum[k] += (eff[f"j_{k}"][active]).double().sum(0)
      alive_steps += int(active.sum())
      ep_steps += active.long()
      hist.push(next_obs["policy"])
      obs = {k: v.clone() for k, v in next_obs.items()}

      finished = terminated | timeout
      all_ids = finished.nonzero().squeeze(-1)
      if all_ids.numel() == 0:
        continue
      ids = (finished & active).nonzero().squeeze(-1)  # episodes to record
      effs = torch.stack([ep_eff[k][ids] for k in _EFFORTS], -1).tolist()
      for k, c, s, r, es, t in zip(
        job_rep[env_job[ids]].tolist(),
        env_clip[ids].tolist(),
        ep_steps[ids].tolist(),
        ep_ret[ids].tolist(),
        effs,
        terminated[ids].tolist(),
      ):
        clip_steps = int(lib.clip_len[c]) - 1
        # A completed episode ran exactly its clip; anything else means the env did
        # not play the clip it is credited to.
        if (not t and s != clip_steps) or s > clip_steps:
          raise RuntimeError(
            f"eval bookkeeping: clip {clips[c]} has {clip_steps} steps, episode ran"
            f" {s} ({'terminated' if t else 'completed'})"
          )
        rows.append(
          {
            "clip": clips[c],
            "repeat": k,
            "clip_steps": clip_steps,
            "steps": s,
            "completed": not t,
            "return_norm": r / (R_MAX * clip_steps),
            "step_quality": r / (R_MAX * max(s, 1)),
            **{n: e / max(s, 1) for n, e in zip(_EFFORTS, es)},
          }
        )
        done_steps += clip_steps
      # Next clips for the finished envs; envs without one go idle (still stepped and
      # reset, never recorded).
      n_new = min(ids.numel(), n_jobs - next_job)
      if n_new > 0:
        new_ids = ids[:n_new]
        env_job[new_ids] = torch.arange(next_job, next_job + n_new, device=device)
        env_clip[new_ids] = job_clip[env_job[new_ids]]
        next_job += n_new
      active[ids[n_new:]] = False
      ids = all_ids
      command.assign_clips(ids, env_clip[ids])
      reset_obs, _ = env.reset(env_ids=ids)
      for k in obs:
        obs[k][ids] = reset_obs[k][ids]
      hist.reset(ids, obs["policy"][ids])
      ep_ret[ids] = 0.0
      ep_steps[ids] = 0
      for k in _EFFORTS:
        ep_eff[k][ids] = 0.0
      if progress and len(rows) - t_report >= max(1, n_jobs // 20):
        t_report = len(rows)
        print(f"[eval] {len(rows)}/{n_jobs} episodes, {done_steps}/{total_steps} steps",
              flush=True)
  finally:
    env.close()

  df = pd.DataFrame(rows).sort_values(["clip", "repeat"]).reset_index(drop=True)
  df["category"] = _categories(subset_yaml, df["clip"])
  w = df["clip_steps"].to_numpy(float)
  fail_rate = (~df["completed"]).groupby(df["clip"]).mean()
  summary = {
    "clips": float(fail_rate.size),
    "repeats": float(repeats),
    "action_noise": float(action_noise),
    "episodes": float(len(df)),
    "failed": float((~df["completed"]).sum()),
    "fail_rate": float((~df["completed"]).mean()),
    "clips_failed_any": float((fail_rate > 0).sum()),
    "clips_failed_all": float((fail_rate == 1).sum()),
    "return_norm_mean": float(df["return_norm"].mean()),
    "return_norm_frame_weighted": float(np.average(df["return_norm"], weights=w)),
    "step_quality_mean": float(df["step_quality"].mean()),
    "completion_frames": float(df["steps"].sum() / w.sum()),
    **{
      f"{k}_mean": float(np.average(df[k], weights=df["steps"].clip(lower=1)))
      for k in _EFFORTS
    },
  }
  joints = pd.DataFrame(
    {
      "joint": geom.joint_names,
      **{k: (joint_sum[k] / max(alive_steps, 1)).cpu().numpy() for k in _JOINT},
      "tau_max": geom.params.tau_max.double().cpu().numpy(),
    }
  )
  return EvalResult(clips=df, summary=summary, joints=joints)


def _subset_root(subset_yaml: str) -> Path:
  import yaml

  with open(subset_yaml) as f:
    return Path(yaml.safe_load(f)["root"])


def _categories(subset_yaml: str, clip_paths: pd.Series) -> list[str]:
  """Category of each clip from the subset's manifest (`<root>/manifest.csv`)."""
  manifest = _subset_root(subset_yaml) / "manifest.csv"
  if not manifest.exists():
    return [""] * len(clip_paths)
  m = pd.read_csv(manifest, usecols=["path", "category"], dtype=str).fillna("")
  cat = dict(zip(m["path"], m["category"]))
  return [cat.get(p, "") for p in clip_paths]


def per_category(df: pd.DataFrame) -> pd.DataFrame:
  g = df.groupby("category")
  return pd.DataFrame(
    {
      "clips": g["clip"].nunique(),
      "episodes": g.size(),
      "failed": g["completed"].apply(lambda s: int((~s).sum())),
      "fail_rate": g["completed"].apply(lambda s: float((~s).mean())),
      "return_norm": g["return_norm"].mean(),
      **{k: g[k].mean() for k in _EFFORTS},
    }
  ).sort_values(["failed", "return_norm"], ascending=[False, True])
