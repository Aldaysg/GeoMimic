"""Download and convert the motion datasets.

  python -m geomimic.data.download lafan1 --data-dir ~/datasets
  python -m geomimic.data.download bones-seed --data-dir ~/datasets [--workers N]

LAFAN1: Unitree's G1 retargets (ungated, 40 clips, 87 MB) -> `<data>/lafan1_g1_npz50`
with `subsets/all.yaml` (see `geomimic.data.lafan1`).

BONES-SEED: gated on Hugging Face. Accept the license on
huggingface.co/datasets/bones-studio/seed, then log in on this machine
(`uv run hf auth login`). Downloads `g1.tar.gz` (23.5 GB) and the clip metadata,
extracts the G1 CSVs, converts them with MorphMimic's `convert_seed` (50 Hz npz,
≈ 91 GB) and builds its subsets (`tiny, 1h, 7h, 40h, all`) in
`<data>/seed_g1_npz50/subsets`. Plan ≈ 220 GB free during the conversion; pass
`--delete-archives` to remove the archive and the CSVs afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

LAFAN1_REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"
SEED_REPO = "bones-studio/seed"
SEED_ARCHIVE = "g1.tar.gz"
SEED_METADATA = "metadata/seed_metadata_v004.csv"


def _get(url: str, dest: Path) -> None:
  dest.parent.mkdir(parents=True, exist_ok=True)
  tmp = dest.with_name(dest.name + ".part")
  with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
    shutil.copyfileobj(r, f)
  os.replace(tmp, dest)


def lafan1(data_dir: Path) -> Path:
  from geomimic.data.lafan1 import convert_all

  raw = data_dir / "lafan1_retarget"
  base = f"https://huggingface.co/datasets/{LAFAN1_REPO}"
  with urllib.request.urlopen(f"https://huggingface.co/api/datasets/{LAFAN1_REPO}/tree/main/g1") as r:
    files = [x["path"] for x in json.load(r)]
  for name in ("LICENSE", "README.md", *files):
    dest = raw / name
    if not dest.exists():
      _get(f"{base}/resolve/main/{name}", dest)
  print(f"LAFAN1: {len(files)} G1 clips in {raw / 'g1'}")
  out = data_dir / "lafan1_g1_npz50"
  convert_all(str(raw / "g1"), str(out))
  return out / "subsets" / "all.yaml"


def bones_seed(data_dir: Path, workers: int, delete_archives: bool) -> Path:
  from huggingface_hub import hf_hub_download
  from huggingface_hub.errors import GatedRepoError

  raw = data_dir / "seed"
  try:
    meta = hf_hub_download(SEED_REPO, SEED_METADATA, repo_type="dataset", local_dir=raw)
    archive = hf_hub_download(SEED_REPO, SEED_ARCHIVE, repo_type="dataset", local_dir=raw)
  except GatedRepoError as e:
    raise SystemExit(
      "BONES-SEED is gated: accept the license on "
      f"https://huggingface.co/datasets/{SEED_REPO} and run `uv run hf auth login`"
      f" on this machine ({e.__class__.__name__})."
    ) from e

  extract = raw / "g1_extracted"
  marker = extract / ".done"
  if not marker.exists():
    print(f"extracting {archive} -> {extract} (this takes a while)")
    with tarfile.open(archive) as tar:
      tar.extractall(extract, filter="data")
    marker.touch()
  csv_dir = _seed_csv_dir(extract)
  out = data_dir / "seed_g1_npz50"
  py = sys.executable
  subprocess.run(
    [py, "-m", "morphmimic.scripts.convert_seed", "--csv-dir", str(csv_dir),
     "--metadata", meta, "--out-dir", str(out), "--workers", str(workers)],
    check=True,
  )
  subprocess.run(
    [py, "-m", "morphmimic.scripts.build_subsets",
     "--manifest", str(out / "manifest.csv"), "--out-dir", str(out / "subsets")],
    check=True,
  )
  if delete_archives:
    Path(archive).unlink(missing_ok=True)
    shutil.rmtree(extract, ignore_errors=True)
  return out / "subsets"


def _seed_csv_dir(root: Path) -> Path:
  """The directory holding `<session>/<clip>.csv` (convert_seed's --csv-dir)."""
  first = next(root.rglob("*.csv"), None)
  if first is None:
    raise FileNotFoundError(f"no CSVs under {root}")
  return first.parent.parent


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("dataset", choices=("lafan1", "bones-seed"))
  ap.add_argument("--data-dir", type=Path, default=Path.home() / "datasets")
  ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
  ap.add_argument("--delete-archives", action="store_true")
  args = ap.parse_args()
  data_dir = args.data_dir.expanduser().resolve()
  if args.dataset == "lafan1":
    print(f"subset: {lafan1(data_dir)}")
  else:
    print(f"subsets: {bones_seed(data_dir, args.workers, args.delete_archives)}")


if __name__ == "__main__":
  main()
