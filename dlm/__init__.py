# SPDX-License-Identifier: GPL-3.0-or-later
"""dlm - controllable LLM deployment on Slurm (no Kubernetes, no Docker, no root)."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "state"
STORE = Path(os.environ.get("DLM_STORE") or ROOT / "store")  # weights, images, caches (see site.env)
TMP = ROOT / "tmp"
OUTPUT = ROOT / "output"
REGISTRY = STATE / "registry"
GATEWAY = STATE / "gateway"
JOBS = STATE / "jobs"
_EXT = ".sif" if os.environ.get("DLM_RUNTIME") == "singularity" else ".sqsh"
IMAGES = {
    name: STORE / "images" / (file + _EXT)
    for name, file in {
        "sglang": "sglang-v0.5.22",
        "vllm": "vllm-v0.32.0",
        "nginx": "nginx",
        "prometheus": "prometheus",
        "grafana": "grafana",
    }.items()
}
HF_HOME = STORE / "hf-cache"
