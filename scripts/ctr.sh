#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Run a command in a container: ctr.sh <image> [--gpus] <cmd...>
# Runtime from $DLM_RUNTIME: enroot (<image>.sqsh) or singularity (<image>.sif).
#
# enroot is used instead of pyxis (srun --container-image): pyxis on these nodes needs /run/user/<uid>,
# which batch jobs don't have, and it ignores ENROOT_RUNTIME_PATH. enroot itself honours our env.
# One read-only container per image is unpacked once under tmp/enroot/data and shared by all jobs.
set -euo pipefail
: "${ROOT:?source scripts/job-env.sh first}"
image=$1; shift
gpus=false
if [ "${1:-}" = "--gpus" ]; then
  shift
  gpus=true
fi
# Per-task Slurm vars a multi-node engine needs (each srun task runs its own ctr.sh).
ctr_env=()
for v in SLURM_PROCID SLURM_NNODES; do
  [ -n "${!v:-}" ] && ctr_env+=("$v=${!v}")
done
# Python packages fixing an image's packaging bugs (scripts/image-overlay.sh) take precedence over the image's.
overlay=${image%.*}.overlay
[ -d "$overlay" ] && ctr_env+=("PYTHONPATH=$overlay")

if [ "${DLM_RUNTIME:-enroot}" = singularity ]; then
  args=(exec --cleanenv --no-home --bind "$ROOT")
  [[ "${DLM_STORE:-$ROOT}/" != "$ROOT"/* ]] && args+=(--bind "$DLM_STORE")
  for e in "${ctr_env[@]}"; do args+=(--env "$e"); done
  if $gpus; then
    # The job's device cgroup already limits the GPUs; Slurm numbers them from 0 for us.
    args+=(--nv --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}")
    if [ -n "${DLM_CUDA_COMPAT:-}" ]; then
      # --nv puts the host driver libs first; the image's forward-compat libcuda must win instead.
      # shellcheck disable=SC2016  # expanded inside the container
      exec singularity "${args[@]}" "$image" sh -c \
        'export LD_LIBRARY_PATH=$(ls -d /usr/local/cuda*/compat | head -1):$LD_LIBRARY_PATH; exec "$@"' sh "$@"
    fi
  fi
  exec singularity "${args[@]}" "$image" "$@"
fi

gpu_ids=void
if $gpus; then
  # UUIDs, not SLURM_JOB_GPUS: inside the job's device cgroup the driver renumbers GPUs from 0,
  # so physical indices like "4,5" are unknown to nvidia-container-cli.
  gpu_ids=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)
  gpu_ids=${gpu_ids:-void}
fi
name=dlm-$(basename "$image" .sqsh)

if ! enroot list | grep -qx "$name"; then
  (
    flock 9                            # concurrent jobs: only one unpacks
    if ! enroot list | grep -qx "$name"; then
      enroot create -n "$name" "$image" >&2
      # Run our command as-is instead of passing it to the image ENTRYPOINT (like pyxis
      # --no-container-entrypoint). enroot's --rc can't be used: it cp -p's onto NFS and fails.
      sed -i "s|^    exec '.*' \"\$@\"\$|    exec \"\$@\"|" "$ENROOT_DATA_PATH/$name/etc/rc"
    fi
  ) 9>"$ENROOT_DATA_PATH/.$name.lock"
fi

env_args=(-e NVIDIA_VISIBLE_DEVICES="$gpu_ids" -e "NVIDIA_DRIVER_CAPABILITIES=compute,utility")
for e in "${ctr_env[@]}"; do env_args+=(-e "$e"); done
if [ "$gpu_ids" != void ]; then
  n=$(tr ',' '\n' <<<"$gpu_ids" | wc -l)
  env_args+=(-e CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((n - 1)))")   # renumbered 0..n-1 inside
fi
mounts=(--mount "$ROOT:$ROOT")
[[ "${DLM_STORE:-$ROOT}/" != "$ROOT"/* ]] && mounts+=(--mount "$DLM_STORE:$DLM_STORE")
# enroot waits only 30 s for the shared rootfs lock (held while another job sets up its container,
# slow across nodes on NFS), so retry that failure. Signals (scancel, sweep stop) are forwarded.
errf=$(mktemp "$ROOT/tmp/ctr-err.XXXXXX")
trap 'rm -f "$errf"' EXIT
for attempt in 1 2 3 4 5; do
  : >"$errf"
  enroot start "${env_args[@]}" "${mounts[@]}" "$name" "$@" 2> >(tee "$errf" >&2) &
  pid=$!
  trap 'kill -TERM $pid 2>/dev/null' TERM INT
  rc=0
  while :; do
    wait $pid && rc=0 || rc=$?
    kill -0 $pid 2>/dev/null || break   # wait was interrupted by a forwarded signal; keep waiting
  done
  trap - TERM INT
  grep -q 'Could not acquire rootfs lock' "$errf" || exit $rc
  echo "ctr.sh: rootfs lock busy (attempt $attempt), retrying" >&2
  sleep $((RANDOM % 20 + 10))
done
exit "$rc"
