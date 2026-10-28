#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Report what a compute node offers for serving (driver, GPU links, container runtime, network).
# Read-only diagnostics; every check runs even if an earlier one fails. Submit with the cluster's
# own flags, e.g.:
#   sbatch -A <account> -p <partition> --qos=<debug-qos> --nodes=1 --gres=gpu:4 --time=00:10:00 \
#     --output=state/logs/preflight-%j.out scripts/preflight.sh [image.sif]
# The optional image is used to check that `singularity exec --nv` sees the GPUs.
set -uo pipefail
image=${1:-}

section() { printf '\n== %s\n' "$*"; }
run() { echo "\$ $*"; "$@" 2>&1 || echo "(exit $?)"; }

section node
run hostname
run uname -m
run nproc
run free -g
run df -h /dev/shm "${TMPDIR:-/tmp}"
echo "memlock: $(ulimit -l)"
env | grep -E '^SLURM_(JOB_ID|JOB_NODELIST|GPUS|JOB_GPUS|CPUS_ON_NODE|MEM_PER_NODE)=' | sort

section gpus
run nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap --format=csv
run nvidia-smi topo -m
run nvidia-smi nvlink --status -i 0
nvidia-smi | grep -m1 'CUDA Version' || true

section "container runtimes"
for c in enroot singularity apptainer; do
  printf '%-12s %s\n' "$c" "$(command -v "$c" || echo missing)"
done
run singularity --version
grep -rs pyxis /etc/slurm/plugstack.conf /etc/slurm/plugstack.conf.d/ || echo "pyxis: not configured"
if [ -n "$image" ]; then
  run singularity exec --nv "$image" nvidia-smi -L
  # Engine images may be built for a newer CUDA than the host driver; datacenter GPUs can bridge that with
  # the image's forward-compat libs, which --nv's host driver libs shadow unless put first on the path.
  # Triton only compiles kernels defined in a file, so the probe is written to /tmp (the job's tmpfs).
  probe=${TMPDIR:-/tmp}/dlm-probe.py
  echo 'import torch, triton, triton.language as tl
@triton.jit
def k(x, n: tl.constexpr):
    tl.store(x + tl.arange(0, n), tl.arange(0, n))
print("torch", torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count())
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("matmul ok", float((a @ a).float().abs().mean()) > 0)
x = torch.zeros(16, device="cuda", dtype=torch.int32); k[(1,)](x, 16); torch.cuda.synchronize()
print("triton ok", x.tolist() == list(range(16)))' >"$probe"
  for compat in no yes; do
    section "torch probe (forward-compat libs first: $compat)"
    if [ $compat = yes ]; then
      singularity exec --nv "$image" sh -c 'ls -d /usr/local/cuda*/compat 2>/dev/null' || echo "(no compat dir in image)"
      # shellcheck disable=SC2016  # expanded inside the container
      run singularity exec --nv --env TRITON_CACHE_DIR=/tmp/triton "$image" sh -c \
        'export LD_LIBRARY_PATH=$(ls -d /usr/local/cuda*/compat | head -1):$LD_LIBRARY_PATH; exec python3 "$0"' "$probe"
    else
      run singularity exec --nv --env TRITON_CACHE_DIR=/tmp/triton "$image" python3 "$probe"
    fi
  done
fi

section network
run ip -br addr
run ls /sys/class/infiniband
run ibv_devinfo -l
for d in /sys/class/infiniband/*/ports/*; do
  [ -e "$d/state" ] && echo "$d: $(cat "$d/state") $(cat "$d/rate") $(cat "$d/link_layer")"
done
echo "internet: $(curl -s -o /dev/null -m 5 -w '%{http_code}' https://huggingface.co || echo unreachable)"

section modules
module -t avail 2>&1 | grep -iE '^(cuda|nccl|hpcx|openmpi)' | sort -u
