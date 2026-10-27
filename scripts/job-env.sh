# shellcheck shell=bash
# Sourced by every generated sbatch script. Everything lives under the project dir; nothing on the node.
export ROOT=/storage/hackathon_teams/eai-team07/sid/deploy_llm

# enroot scratch -> project tmp/ (one shared rootfs per image is unpacked under data/, see ctr.sh)
export ENROOT_CACHE_PATH=$ROOT/tmp/enroot/cache
export ENROOT_DATA_PATH=$ROOT/tmp/enroot/data
export ENROOT_TEMP_PATH=$ROOT/tmp/enroot/temp
# default is /run/user/<uid>, which only exists with a login session - batch jobs have none
export ENROOT_RUNTIME_PATH=$ROOT/tmp/enroot/run/${SLURM_JOB_ID:-local}
# Weights are pre-downloaded and pinned; jobs never touch the network for models.
export HF_HOME=$ROOT/store/hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
# Persistent compile/JIT caches make restarts much faster.
export XDG_CACHE_HOME=$ROOT/store/cache/xdg
export TRITON_CACHE_DIR=$ROOT/store/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/store/cache/inductor
export VLLM_CACHE_ROOT=$ROOT/store/cache/vllm
export FLASHINFER_WORKSPACE_BASE=$ROOT/store/cache/flashinfer
export CUDA_CACHE_PATH=$ROOT/store/cache/nv
export PYTHONPATH=$ROOT
# enroot doesn't pass the host env and an image's own ENV would win, so container commands run as `env $DLM_ENV ...`.
DLM_ENV="HF_HOME=$HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 XDG_CACHE_HOME=$XDG_CACHE_HOME"
DLM_ENV+=" TRITON_CACHE_DIR=$TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR VLLM_CACHE_ROOT=$VLLM_CACHE_ROOT"
DLM_ENV+=" FLASHINFER_WORKSPACE_BASE=$FLASHINFER_WORKSPACE_BASE CUDA_CACHE_PATH=$CUDA_CACHE_PATH"
# Some libraries (tilelang, sglang custom all-reduce) write under $HOME/.cache regardless of XDG,
# and home is read-only in the container: give them a writable HOME on /storage.
DLM_ENV+=" HOME=$ROOT/store/cache/home TILELANG_CACHE_DIR=$ROOT/store/cache/tilelang"
# enroot does not pass the host env; serve.py needs the job id for logs/registry.
DLM_ENV+=" SLURM_JOB_ID=${SLURM_JOB_ID:-local}"
export DLM_ENV
mkdir -p "$ROOT/store/cache/home" "$ROOT/store/cache/tilelang" "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_TEMP_PATH" "$ENROOT_RUNTIME_PATH" "$ROOT/state/logs"
