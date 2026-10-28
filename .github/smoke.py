# SPDX-License-Identifier: GPL-3.0-or-later
"""CI smoke deploy: write gateway.json (via dlm.render) and a serve.py spec that runs vLLM (CPU build).

    python .github/smoke.py <served_name> <snapshot_dir> <vllm_executable>
Prints the spec path. Slurm/enroot are bypassed; scripts/serve.py and dlm.gateway run unchanged.
"""

import json
import sys

from dlm import JOBS, STATE
from dlm.render import _write, render_gateway

name, snapshot, vllm = sys.argv[1:4]
stack = {
    "slurm": {"partition": "ci"},
    "gateway": {"port": 8080, "prometheus_port": 9090, "grafana_port": 3000, "api_key": True},
}
render_gateway(stack, [{"served_name": name, "gateway": {"max_concurrency": 4}}])

cmd = [vllm, "serve", snapshot, "--served-model-name", name, "--host", "0.0.0.0", "--port", "{PORT}"]
cmd += ["--max-model-len", "2048", "--dtype", "float32"]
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
    "env": {"VLLM_CPU_KVCACHE_SPACE": "1", "HF_HUB_OFFLINE": "1"},
}
_write(JOBS / "smoke.json", json.dumps(spec, indent=1))
print(JOBS / "smoke.json")
