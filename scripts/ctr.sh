#!/bin/bash
# Run a command in an enroot container: ctr.sh <image.sqsh> [--gpus] <cmd...>
#
# Used instead of pyxis (srun --container-image): pyxis on these nodes needs /run/user/<uid>,
# which batch jobs don't have, and it ignores ENROOT_RUNTIME_PATH. enroot itself honours our env.
# One read-only container per image is unpacked once under tmp/enroot/data and shared by all jobs.
set -euo pipefail
: "${ROOT:?source scripts/job-env.sh first}"
image=$1; shift
gpus=void
if [ "${1:-}" = "--gpus" ]; then
  shift
  # UUIDs, not SLURM_JOB_GPUS: inside the job's device cgroup the driver renumbers GPUs from 0,
  # so physical indices like "4,5" are unknown to nvidia-container-cli.
  gpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)
  gpus=${gpus:-void}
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

env_args=(-e NVIDIA_VISIBLE_DEVICES="$gpus" -e "NVIDIA_DRIVER_CAPABILITIES=compute,utility")
if [ "$gpus" != void ]; then
  n=$(tr ',' '\n' <<<"$gpus" | wc -l)
  env_args+=(-e CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((n - 1)))")   # renumbered 0..n-1 inside
fi
# exec: signals (scancel, sweep stop) go straight to the container process
exec enroot start "${env_args[@]}" --mount "$ROOT:$ROOT" "$name" "$@"
