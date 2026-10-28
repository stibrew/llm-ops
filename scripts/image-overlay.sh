#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Build a python overlay for an engine image: <image>.overlay/ is put first on PYTHONPATH by ctr.sh.
# Fixes packaging bugs without rebuilding the image. Run on a node with internet (login/serial).
#   scripts/image-overlay.sh <image.sif|.sqsh> <pip requirement>... [-- <extra pip args>]
#
# Known fix: vllm/vllm-openai:v0.32.0-x86_64-cu129 ships torchcodec 0.17.0 built for CUDA 13
# (needs libnvrtc.so.13), and vLLM only tolerates ImportError there, so `vllm serve` dies on import.
# There is no cu129 build of 0.17; the CPU one is enough (vLLM only decodes audio with it):
#   scripts/image-overlay.sh $DLM_STORE/images/vllm-v0.32.0.sif torchcodec==0.17.0 \
#     -- --index-url https://download.pytorch.org/whl/cpu
set -euo pipefail
image=$1; shift
reqs=()
while [ $# -gt 0 ] && [ "$1" != -- ]; do reqs+=("$1"); shift; done
[ "${1:-}" = -- ] && shift
out=${image%.*}.overlay
[ -d "$out" ] && { echo "$out exists; remove it to rebuild"; exit 1; }
pyver=$(singularity exec "$image" python3 -c 'import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null)
# No deps: everything else must keep coming from the image.
python3 -m pip install --quiet --no-deps --only-binary=:all: --target "$out" \
  --python-version "$pyver" --platform manylinux_2_28_x86_64 "$@" "${reqs[@]}"
echo "overlay for $image (python $pyver): $out"
ls "$out"
