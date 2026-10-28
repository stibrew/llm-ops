# SPDX-License-Identifier: GPL-3.0-or-later
# shellcheck shell=bash
# Sourced by every generated sbatch script. Code and state live in the project dir; big artifacts in $DLM_STORE.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export ROOT
# Site profile (runtime, store location, modules): site.env -> sites/<cluster>.env
# shellcheck source=/dev/null
[ -f "$ROOT/site.env" ] && source "$ROOT/site.env"
export DLM_RUNTIME=${DLM_RUNTIME:-enroot} DLM_STORE=${DLM_STORE:-$ROOT/store}

# enroot scratch -> project tmp/ (one shared rootfs per image is unpacked under data/, see ctr.sh)
export ENROOT_CACHE_PATH=$ROOT/tmp/enroot/cache
export ENROOT_DATA_PATH=$ROOT/tmp/enroot/data
export ENROOT_TEMP_PATH=$ROOT/tmp/enroot/temp
# default is /run/user/<uid>, which only exists with a login session - batch jobs have none
export ENROOT_RUNTIME_PATH=$ROOT/tmp/enroot/run/${SLURM_JOB_ID:-local}
# Weights are pre-downloaded and pinned; jobs never touch the network for models.
export HF_HOME=$DLM_STORE/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
# Persistent compile/JIT caches make restarts much faster.
export XDG_CACHE_HOME=$DLM_STORE/cache/xdg
export TRITON_CACHE_DIR=$DLM_STORE/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$DLM_STORE/cache/inductor
export VLLM_CACHE_ROOT=$DLM_STORE/cache/vllm
export FLASHINFER_WORKSPACE_BASE=$DLM_STORE/cache/flashinfer
export CUDA_CACHE_PATH=$DLM_STORE/cache/nv
export PYTHONPATH=$ROOT
# Containers don't get the host env (enroot never, singularity runs --cleanenv) and an image's own ENV
# would win, so container commands run as `env $DLM_ENV ...`.
DLM_ENV="HF_HOME=$HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 XDG_CACHE_HOME=$XDG_CACHE_HOME"
DLM_ENV+=" TRITON_CACHE_DIR=$TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"
DLM_ENV+=" FLASHINFER_WORKSPACE_BASE=$FLASHINFER_WORKSPACE_BASE CUDA_CACHE_PATH=$CUDA_CACHE_PATH"
# Some libraries (tilelang, sglang custom all-reduce) write under $HOME/.cache regardless of XDG,
# and home is read-only in the container: give them a writable HOME in the store.
DLM_ENV+=" HOME=$DLM_STORE/cache/home TILELANG_CACHE_DIR=$DLM_STORE/cache/tilelang"
# serve.py needs the job id for logs/registry, and honours DLM_NODE_IP if the default route is wrong.
DLM_ENV+=" SLURM_JOB_ID=${SLURM_JOB_ID:-local}${DLM_NODE_IP:+ DLM_NODE_IP=$DLM_NODE_IP}"
DLM_ENV+="${DLM_SITE_ENV:+ $DLM_SITE_ENV}"
export DLM_ENV
mkdir -p "$DLM_STORE/cache/home" "$DLM_STORE/cache/tilelang" "$ROOT/state/logs"
if [ "$DLM_RUNTIME" = enroot ]; then
  mkdir -p "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_TEMP_PATH" "$ENROOT_RUNTIME_PATH"
fi
