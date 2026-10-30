#!/usr/bin/env bash
# Install GeoMimic on a new Linux machine with an NVIDIA GPU.
#
#   bash scripts/install.sh                 # environment + LAFAN1 + tests
#   bash scripts/install.sh --bones-seed    # also BONES-SEED (gated, ~23.5 GB download)
#
# Options:
#   --bones-seed        download and convert BONES-SEED (needs `uv run hf auth login`
#                       with an account that accepted the dataset license; ~220 GB free)
#   --delete-archives   remove the BONES-SEED archive and CSVs after conversion
#   --no-lafan1         skip LAFAN1
#   --no-tests          skip the test suite
#   --data-dir DIR      dataset root (default ~/datasets, or $DATA_DIR)
#
# Needs: NVIDIA driver >= 570 (CUDA 12.8; RTX 50xx / Blackwell), git, curl, a C
# compiler (`sudo apt install build-essential` if none). Installs uv if missing.
set -euo pipefail
cd "$(dirname "$0")/.."

BONES=0; DELETE=""; LAFAN=1; TESTS=1
DATA_DIR=${DATA_DIR:-$HOME/datasets}
while [ $# -gt 0 ]; do
  case "$1" in
    --bones-seed) BONES=1 ;;
    --delete-archives) DELETE="--delete-archives" ;;
    --no-lafan1) LAFAN=0 ;;
    --no-tests) TESTS=0 ;;
    --data-dir) DATA_DIR="$2"; shift ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done
export DATA_DIR

say() { printf '\n== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

say "GPU and driver"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found: install the NVIDIA driver (>= 570)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[ "$drv" -ge 570 ] || die "driver $drv is too old; CUDA 12.8 wheels need >= 570"

say "C compiler (for Triton / torch.compile)"
source scripts/env.sh
[ -n "${CC:-}" ] || die "no C compiler found: sudo apt install build-essential"
echo "CC=$CC"

say "uv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

say "Python environment (Python 3.11, MorphMimic, mjlab, torch cu128)"
uv sync
uv run python -c "import torch, mujoco, warp, morphmimic, geomimic; \
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), \
'|', torch.cuda.get_device_name(0), '| sm', torch.cuda.get_device_capability(0))"

say "Weights & Biases (entity ${WANDB_ENTITY:-aldaysg-unam})"
wb_check() {
  uv run python -c "from geomimic.train.monitoring import check_wandb_access as c; \
print('logged in as', c('${WANDB_ENTITY:-aldaysg-unam}'))"
}
if ! wb_check; then
  if [ -n "${WANDB_API_KEY:-}" ]; then
    die "WANDB_API_KEY is set in your environment and belongs to another account: unset it (check ~/.bashrc) and re-run"
  fi
  echo "running 'uv run wandb login --relogin': paste the API key of the account with access"
  uv run wandb login --relogin
  wb_check || die "W&B account still cannot access the entity"
fi

if [ "$LAFAN" = 1 ]; then
  say "LAFAN1 (G1, 40 clips) -> $DATA_DIR/lafan1_g1_npz50"
  uv run python -m geomimic.data.download lafan1 --data-dir "$DATA_DIR"
fi

if [ "$BONES" = 1 ]; then
  say "BONES-SEED (G1) -> $DATA_DIR/seed_g1_npz50"
  mkdir -p "$DATA_DIR"
  free_gb=$(df -BG --output=avail "$DATA_DIR" | tail -1 | tr -dc 0-9)
  [ "$free_gb" -ge 220 ] || echo "WARNING: only ${free_gb} GB free in $DATA_DIR; ~220 GB needed during conversion"
  if ! uv run hf auth whoami >/dev/null 2>&1; then
    echo "not logged in to Hugging Face: running 'uv run hf auth login'"
    uv run hf auth login
  fi
  uv run python -m geomimic.data.download bones-seed --data-dir "$DATA_DIR" $DELETE
fi

if [ "$TESTS" = 1 ]; then
  say "Tests"
  uv run python -m pytest tests -q
fi

say "Done"
echo "Batch preset for this GPU: NUM_ENVS=$NUM_ENVS IMAG_BATCH=$IMAG_BATCH WM_BATCH=$WM_BATCH"
echo "Check it fits:   bash scripts/mem_probe.sh"
echo "Resume baseline: bash scripts/resume_baseline.sh"
echo "New training:    bash scripts/train_new.sh <run_name> [lafan1|seed:<subset>|<yaml>] [extra flags]"
