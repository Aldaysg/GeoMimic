# Source me: sets the C compiler Triton needs and batch sizes for this GPU.
#   source scripts/env.sh
# Override any preset by exporting NUM_ENVS / IMAG_BATCH / WM_BATCH before sourcing.

# Triton (torch.compile, some CUDA backward kernels) needs a C compiler as `cc`/`gcc`
# or in $CC.
if [ -z "${CC:-}" ]; then
  for c in cc gcc gcc-14 gcc-13 gcc-12 gcc-11 clang; do
    if command -v "$c" >/dev/null 2>&1; then export CC="$c"; break; fi
  done
fi

# Batch presets by GPU memory (MiB), measured on LAFAN1 with r_geo on
# (docs/DECISIONS.md): 4096/4096 needs > 20 GB; 2048/2048 peaks at 17.0 GB; the
# 16 GB preset (2048 envs, 1536 imagined rollouts) is an estimate of ≈ 14.4 GB —
# check it with scripts/mem_probe.sh on a new card.
_mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
_mem=${_mem:-0}
if   [ "$_mem" -ge 40000 ]; then _p=(4096 4096 2048)
elif [ "$_mem" -ge 20000 ]; then _p=(2048 2048 2048)
elif [ "$_mem" -ge 15500 ]; then _p=(2048 1536 2048)
else                             _p=(1024 1024 1024)
fi
export NUM_ENVS=${NUM_ENVS:-${_p[0]}}
export IMAG_BATCH=${IMAG_BATCH:-${_p[1]}}
export WM_BATCH=${WM_BATCH:-${_p[2]}}
export DATA_DIR=${DATA_DIR:-$HOME/datasets}
unset _mem _p
