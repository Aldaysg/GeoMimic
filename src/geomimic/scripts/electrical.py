"""Motor electrical power of evaluated policies, from the evaluator's joints.csv.

  uv run python -m geomimic.scripts.electrical eval/p11b_joints            # all runs
  uv run python -m geomimic.scripts.electrical eval/p11b_joints --control nn_w0_it120000_clean

Model (per joint, after Deniz et al. 2026, arXiv:2606.15915, Eq. 3, without the
friction terms): P = b_j τ_j² + max(τ_j q̇_j, 0), i.e. copper loss plus positive
mechanical power, no regeneration (`--regen` instead nets the negative part). The
friction terms depend on joint speed only; policies tracking the same references move
at about the same speeds, so they cancel in comparisons and are left out.

Copper coefficients b_j [W/(N·m)²] (mjlab's G1 actuator groups):
  - 5020 (shoulders, elbows, wrist roll): 0.36, the mean of the paper's identified
    shoulder and elbow values (0.28–0.42; measured on a G1 arm, joint-side torque).
  - 2 × 5020 in parallel (ankles, waist roll / pitch): 0.18 (equal sharing halves it).
  - 7520-14 (hip pitch / yaw, waist yaw) and 7520-22 (hip roll, knees): not published.
    Scaled from 5020 as b ∝ 1 / (n K_m)², K_m² ∝ D⁴ for the same stator length
    (75 vs 50 mm: ×5) and joint gear ratios n = 14.3 / 22.5 vs 16: 0.09 and 0.036.
    `--leg-scale` multiplies both (default sweep ¼, 1, 4) to show what the unknown
    constants do to the comparison.
  - 4010 (wrist pitch / yaw): 0.38 (the paper's wrist pitch); negligible torque.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

B_5020 = 0.36
GROUPS = [  # regex on joint name, coefficient, unknown (scaled by --leg-scale)
  (r".*_ankle_(pitch|roll)_joint|waist_(roll|pitch)_joint", B_5020 / 2, False),
  (r".*_hip_(pitch|yaw)_joint|waist_yaw_joint", 0.09, True),
  (r".*_hip_roll_joint|.*_knee_joint", 0.036, True),
  (r".*_wrist_(pitch|yaw)_joint", 0.38, False),
  (r".*_(shoulder_.*|elbow|wrist_roll)_joint", B_5020, False),
]
PARTS = {"ankle": r".*_ankle_", "hip+knee": r".*_(hip|knee)_", "waist": r"waist_",
         "arm": r".*_(shoulder|elbow|wrist)_"}


def coefficient(joint: str, leg_scale: float) -> float:
  for pat, b, unknown in GROUPS:
    if re.fullmatch(pat, joint):
      return b * (leg_scale if unknown else 1.0)
  raise ValueError(f"no motor group for {joint}")


def power(j: pd.DataFrame, leg_scale: float, regen: bool) -> dict[str, float]:
  b = j["joint"].map(lambda n: coefficient(n, leg_scale))
  copper = b * j["tau_sq"]
  mech = j["pos_power"] + (j["neg_power"] if regen else 0.0)
  out = {"copper": copper.sum(), "mech": mech.sum()}
  out["total"] = out["copper"] + out["mech"]
  for name, pat in PARTS.items():
    m = j["joint"].str.match(pat)
    out[name] = float((copper[m] + mech[m]).sum())
  return out


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("eval_dir", type=Path, help="directory of evaluations, each with joints.csv")
  ap.add_argument("--control", default="nn_w0_it120000_clean")
  ap.add_argument("--leg-scale", type=float, nargs="+", default=[0.25, 1.0, 4.0])
  ap.add_argument("--regen", action="store_true", help="net negative mechanical power")
  args = ap.parse_args()

  joints = {p.parent.name: pd.read_csv(p) for p in sorted(args.eval_dir.glob("*/joints.csv"))}
  if args.control not in joints:
    raise SystemExit(f"no {args.control}/joints.csv in {args.eval_dir}")
  for s in args.leg_scale:
    rows = {n: power(j, s, args.regen) for n, j in joints.items()}
    df = pd.DataFrame(rows).T
    c = df.loc[args.control]
    rel = (100 * (df / c - 1)).round(1)
    print(f"\nleg copper ×{s:g}: control {c['total']:.0f} W "
          f"(copper {100 * c['copper'] / c['total']:.0f} %; ankle {c['ankle']:.0f}, "
          f"hip+knee {c['hip+knee']:.0f}, waist {c['waist']:.0f}, arm {c['arm']:.0f} W)")
    print("change vs control, %:")
    print(rel.drop(index=args.control).sort_values("total").to_string())


if __name__ == "__main__":
  main()
