# SPDX-License-Identifier: GPL-3.0-or-later
"""CI smoke deploy: write gateway.json (via dlm.render) and a serve.py spec that runs vLLM-CPU in Docker.

    python .github/smoke.py <served_name> <snapshot_dir> <vllm_image>
Prints the spec path. Slurm/enroot are bypassed; scripts/serve.py and dlm.gateway run unchanged.
"""

import json
import sys
from pathlib import Path

from dlm import JOBS, STATE
from dlm.render import _write, render_gateway

name, snapshot, image = sys.argv[1:4]
repo = Path(snapshot).parents[1]  # snapshot files symlink into ../../blobs
stack = {
    "slurm": {"partition": "ci"},
    "gateway": {"port": 8080, "prometheus_port": 9090, "grafana_port": 3000, "api_key": True},
}
render_gateway(stack, [{"served_name": name, "gateway": {"max_concurrency": 4}}])

cmd = ["docker", "run", "--rm", "--name", "smoke-engine", "--network", "host", "--shm-size", "2g"]
cmd += ["-e", "VLLM_CPU_KVCACHE_SPACE=1", "-e", "HF_HUB_OFFLINE=1", "-v", f"{repo}:{repo}:ro"]
cmd += ["--entrypoint", "vllm", image, "serve", snapshot, "--served-model-name", name]
cmd += ["--host", "0.0.0.0", "--port", "{PORT}", "--max-model-len", "2048", "--dtype", "float32"]
spec = {
    "name": name,
    "served_name": name,
    "engine": "vllm",
    "tp": 1,
    "replicas": 1,
    "cmd": cmd,
    "base_port": 30000,
    "registry_dir": str(STATE / "registry"),
    "log_dir": str(STATE / "logs"),
    "startup_timeout_s": 1500,
}
_write(JOBS / "smoke.json", json.dumps(spec, indent=1))
print(JOBS / "smoke.json")
