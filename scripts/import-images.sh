#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Import the pinned container images as squashfs files (run on the login node; no root needed).
# Writes <image>.json next to each .sqsh with the registry digest, for provenance.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export TMPDIR=$ROOT/tmp ENROOT_CACHE_PATH=$ROOT/tmp/enroot/cache ENROOT_DATA_PATH=$ROOT/tmp/enroot/data ENROOT_TEMP_PATH=$ROOT/tmp/enroot/temp
mkdir -p "$ROOT/store/images" "$ROOT/tmp/logs"

# Official sources only.
IMAGES=(
  "nginx            docker.io  library/nginx         1.30.6"
  "prometheus       docker.io  prom/prometheus       v3.15.0"
  "grafana          docker.io  grafana/grafana       13.0.11"
  "sglang-v0.5.22   docker.io  lmsysorg/sglang       v0.5.22"
  # vllm: needs an enroot temp dir with overlayfs whiteout support (not NFS), e.g. ENROOT_TEMP_PATH=/dev/shm/...
  # "vllm-v0.32.0     docker.io  vllm/vllm-openai      v0.32.0-x86_64"
)

for line in "${IMAGES[@]}"; do
  read -r name registry repo tag <<<"$line"
  out=$ROOT/store/images/$name.sqsh
  ref=$([ "$registry" = docker.io ] && echo "docker://${repo#library/}:$tag" || echo "docker://$registry#$repo:$tag")
  if [ ! -f "$out" ]; then
    echo "== importing $ref"
    enroot import -o "$out" "$ref" > "$ROOT/tmp/logs/import-$name.log" 2>&1
  fi
  if [ ! -f "${out%.sqsh}.json" ]; then
    python3 "$ROOT/scripts/image_digest.py" "$registry" "$repo" "$tag" "$out" > "${out%.sqsh}.json"
  fi
  echo "ok $name $(python3 -c "import json;print(json.load(open('${out%.sqsh}.json'))['digest'])")"
done
