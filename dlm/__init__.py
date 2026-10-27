"""dlm - controllable LLM deployment on Slurm (no Kubernetes, no Docker, no root)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE = ROOT / "state"
STORE = ROOT / "store"
TMP = ROOT / "tmp"
OUTPUT = ROOT / "output"
REGISTRY = STATE / "registry"
GATEWAY = STATE / "gateway"
JOBS = STATE / "jobs"
IMAGES = {
    "sglang": STORE / "images" / "sglang-v0.5.22.sqsh",
    "vllm": STORE / "images" / "vllm-v0.32.0.sqsh",
    "nginx": STORE / "images" / "nginx.sqsh",
    "prometheus": STORE / "images" / "prometheus.sqsh",
    "grafana": STORE / "images" / "grafana.sqsh",
}
HF_HOME = STORE / "hf-cache"
