#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Download pinned model snapshots into $HF_HOME (default store/hf-cache). Resumable: re-run after a timeout.
#   scripts/download-weights.sh <org/model>@<revision> [...]
# Large models exceed a login node's CPU-time limit; submit it to a data-transfer/serial partition instead:
#   HF_HOME=... sbatch -p <serial-partition> --time=04:00:00 --cpus-per-task=8 \
#     --output=state/logs/download-%j.out scripts/download-weights.sh <org/model>@<revision>
set -euo pipefail
ROOT=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
export HF_HOME=${HF_HOME:-$ROOT/store/hf-cache} HF_HUB_DISABLE_TELEMETRY=1
[ $# -gt 0 ] || { sed -n '2,6p' "$0"; exit 1; }

for ref in "$@"; do
  model=${ref%@*} revision=${ref#*@}
  [ "$model" != "$ref" ] || { echo "pin a revision: $ref -> $ref@<sha>"; exit 1; }
  echo "== $model @ $revision -> $HF_HOME"
  "$ROOT/.venv/bin/hf" download "$model" --revision "$revision" --max-workers "${SLURM_CPUS_PER_TASK:-8}"
done
