"""Unitree's LAFAN1 G1 retargets -> MorphMimic 50 Hz npz motions + manifest + subset.

Source: huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset, `g1/*.csv`
(40 clips; retarget BSD-3, Unitree; motions from Ubisoft LAFAN1, CC BY-NC-ND 4.0).
Each row: root xyz (m), root quaternion (qx, qy, qz, qw), 29 G1 joints (rad) in G1
order, 30 FPS, no header. This is the 40-clip LAFAN1 set SuperMimic reports on.

The conversion is MorphMimic's `convert_clip` after parsing: resample to 50 Hz (lerp +
slerp), MuJoCo forward kinematics of all bodies, finite-difference velocities, the same
npz keys and per-frame filter statistics. All clips go into the subset unfiltered (the
LAFAN1 benchmark trains and evaluates on all 40); the manifest still records
MorphMimic's feasibility verdicts for reference.

  python -m geomimic.data.lafan1 --csv-dir ~/datasets/lafan1_retarget/g1 \
    --out-dir ~/datasets/lafan1_g1_npz50
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LAFAN1_FPS = 30
SESSION = "lafan1"


def parse_unitree_csv(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """root_pos [T, 3] m, root_quat [T, 4] wxyz, joint_pos [T, 29] rad (G1 order)."""
  data = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
  if data.shape[1] != 36:
    raise ValueError(f"{path}: expected 36 columns (7 root + 29 joints), got {data.shape[1]}")
  quat = data[:, 3:7][:, [3, 0, 1, 2]]
  quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
  return data[:, :3], quat, data[:, 7:]


def convert_clip(csv_path: str, out_path: str) -> dict:
  from morphmimic.constants import FPS
  from morphmimic.data import seed_convert as sc
  from morphmimic.robots import get_robot

  spec = get_robot("g1")
  model = sc.make_model("g1")
  root_pos, root_quat, joint_pos = sc.resample(
    *parse_unitree_csv(csv_path), LAFAN1_FPS, FPS
  )
  fk = sc.forward_kinematics(
    model,
    root_pos,
    root_quat,
    joint_pos,
    zmin_body_ids=sc.zmin_bodies(model, spec.zmin_exclude_regex),
    feet=sc.foot_geoms(model, spec.foot_geom_regex),
  )
  q = fk.body_quat_w
  body_quat_w = np.where(q[..., :1] < 0.0, -q, q)
  joint_vel, body_lin_vel_w, body_ang_vel_w = sc.finite_diff_velocities(
    joint_pos, fk.body_pos_w, body_quat_w, FPS
  )
  f32 = np.float32
  motion = {
    "fps": np.array(FPS, dtype=np.int64),
    "joint_pos": joint_pos.astype(f32),
    "joint_vel": joint_vel.astype(f32),
    "body_pos_w": fk.body_pos_w.astype(f32),
    "body_quat_w": body_quat_w.astype(f32),
    "body_lin_vel_w": body_lin_vel_w.astype(f32),
    "body_ang_vel_w": body_ang_vel_w.astype(f32),
    "body_names": np.array(sc.body_names(model)),
    "joint_names": np.array(spec.joint_names),
    "z_min": fk.z_min.astype(f32),
    "foot_dist": fk.foot_dist.astype(f32),
    "robot": np.array(spec.name),
    "root_body": np.array(spec.root_body),
  }
  out = Path(out_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_name(out.name + ".tmp")
  with open(tmp, "wb") as f:
    np.savez(f, **motion)
  os.replace(tmp, out)
  return sc.clip_stats(Path(csv_path).stem, motion, "g1")


def convert_all(csv_dir: str, out_dir: str) -> pd.DataFrame:
  from morphmimic.data.filters import name_filter_reject
  from morphmimic.data.manifest import MANIFEST_COLUMNS

  csvs = sorted(Path(csv_dir).expanduser().glob("*.csv"))
  if not csvs:
    raise FileNotFoundError(f"no *.csv under {csv_dir}")
  root = Path(out_dir).expanduser().resolve()
  rows = []
  for path in csvs:
    rel = f"{SESSION}/{path.stem}.npz"
    s = convert_clip(str(path), str(root / rel))
    rows.append(
      {
        "name": path.stem,
        "path": rel,
        "session": SESSION,
        "frames": s["frames"],
        "seconds": s["seconds"],
        "name_reject": name_filter_reject(path.stem) or "",
        "feas_reject": s["feas_reject"] or "",
        # LAFAN1 file stems are <action><take>_<subject>.
        "category": path.stem.split("_")[0].rstrip("0123456789"),
        "package": "lafan1",
      }
    )
    print(f"{path.stem:28s} {s['seconds']:7.1f} s  {s['feas_reject'] or 'ok'}")
  df = pd.DataFrame(rows)[list(MANIFEST_COLUMNS)]
  df.to_csv(root / "manifest.csv", index=False)
  subsets = root / "subsets"
  subsets.mkdir(exist_ok=True)
  hours = float(df["seconds"].sum() / 3600)
  with open(subsets / "all.yaml", "w") as f:
    yaml.safe_dump({"root": str(root), "hours": hours, "clips": list(df["path"])}, f)
  print(f"{len(df)} clips, {hours:.2f} h -> {subsets / 'all.yaml'}")
  return df


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("--csv-dir", required=True)
  ap.add_argument("--out-dir", required=True)
  args = ap.parse_args()
  convert_all(args.csv_dir, args.out_dir)


if __name__ == "__main__":
  main()
