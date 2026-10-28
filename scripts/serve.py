#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run inside the engine container: start N engine replicas on GPU slices, export GPU metrics,
register healthy replicas in the shared registry, deregister on exit.

Stdlib only (runs with the container's python3). Driven by the JSON spec in $DLM_SPEC.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

spec = json.loads(Path(os.environ["DLM_SPEC"]).read_text())
job_id = os.environ.get("SLURM_JOB_ID", "local")
node = socket.gethostname()
log_dir = Path(spec["log_dir"])
log_dir.mkdir(parents=True, exist_ok=True)
registry = Path(spec["registry_dir"])
registry.mkdir(parents=True, exist_ok=True)
children, registered = [], []


def log(msg):
    print(f"[serve {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def node_ip():
    if os.environ.get("DLM_NODE_IP"):
        return os.environ["DLM_NODE_IP"]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))  # no packet is sent; picks the default-route interface
        return s.getsockname()[0]


def free_port(start):
    for port in range(start, start + 1000):
        with socket.socket() as s:
            try:
                s.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port from {start}")


def healthy(port, path):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


GPU_FIELDS = ["utilization.gpu", "memory.used", "memory.total", "power.draw", "temperature.gpu", "clocks.sm"]


class GpuMetrics(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid," + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout
        except Exception:
            out = ""
        lines = []
        for row in out.strip().splitlines():
            cols = [v.strip() for v in row.split(",")]
            if len(cols) != 2 + len(GPU_FIELDS):  # e.g. an nvidia-smi error message
                continue
            idx, uuid, *vals = cols
            for field, val in zip(GPU_FIELDS, vals, strict=True):
                try:
                    float(val)
                except ValueError:
                    continue
                name = "dlm_gpu_" + field.replace(".", "_")
                lines.append(f'{name}{{gpu="{idx}",uuid="{uuid}",node="{node}"}} {val}')
        body = ("\n".join(lines) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def cleanup(*_, code=0):
    for f in registered:
        f.unlink(missing_ok=True)
    for p in children:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    deadline = time.time() + 60
    for p in children:
        try:
            p.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    log("stopped")
    sys.exit(code)


def main():
    signal.signal(signal.SIGTERM, cleanup)
    signal.signal(signal.SIGINT, cleanup)
    ip = node_ip()
    gpus = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g]
    replicas, nnodes = spec["replicas"], spec.get("nnodes", 1)
    rank = int(os.environ.get("SLURM_PROCID", "0"))  # multi-node: one serve.py per node, rank 0 serves
    per_replica = spec["tp"] * spec.get("pp", 1) // nnodes  # GPUs per replica on this node
    if gpus and len(gpus) < per_replica * replicas:
        sys.exit(f"need {per_replica * replicas} GPUs, job has {len(gpus)}: {gpus}")

    metrics_port = free_port(spec["base_port"] + 900)
    srv = ThreadingHTTPServer(("0.0.0.0", metrics_port), GpuMetrics)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"gpu metrics on {ip}:{metrics_port}")

    ports, launched = [], []
    for r in range(replicas):
        port = free_port(spec["base_port"] + r * 10)
        env = dict(os.environ, **spec.get("env", {}))
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus[r * per_replica : (r + 1) * per_replica])
        fill = {"{PORT}": str(port), "{NODE_RANK}": str(rank), "{MASTER_ADDR}": os.environ.get("DLM_MASTER_ADDR", "")}
        cmd = []
        for a in spec["cmd"]:
            for k, v in fill.items():
                a = a.replace(k, v)
            cmd.append(a)
        cmd += ["--headless"] if rank else []
        suffix = f"-n{rank}" if nnodes > 1 else ""
        logf = open(log_dir / f"{spec['name']}-{job_id}-r{r}{suffix}.log", "ab")  # noqa: SIM115 - lives as long as the child
        log(f"replica {r}: GPUs {env.get('CUDA_VISIBLE_DEVICES', 'all')} port {port}\n  {' '.join(cmd)}")
        children.append(subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True))
        ports.append(port)
        launched.append(time.time())

    pending = set(range(replicas)) if rank == 0 else set()  # headless workers serve no API
    deadline = time.time() + spec.get("startup_timeout_s", 3600)
    while pending:
        for r in list(pending):
            if children[r].poll() is not None:
                log(f"replica {r} exited during startup (code {children[r].returncode}); see logs")
                cleanup(code=1)
            if healthy(ports[r], "/health"):
                pending.discard(r)
                entry = {
                    "name": spec["name"],
                    "served_name": spec["served_name"],
                    "engine": spec["engine"],
                    "ip": ip,
                    "port": ports[r],
                    "metrics_port": metrics_port,
                    "replica": r,
                    "job_id": job_id,
                    "node": node,
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "startup_s": round(time.time() - launched[r], 1),  # launch -> first healthy
                }
                if spec.get("register", True):
                    f = registry / f"{spec['served_name']}__{job_id}__r{r}.json"
                    tmp = f.with_suffix(".tmp")
                    tmp.write_text(json.dumps(entry))
                    tmp.rename(f)
                    registered.append(f)
                if spec.get("ready_file"):
                    Path(spec["ready_file"]).write_text(
                        json.dumps({"ports": ports, "ip": ip, "metrics_port": metrics_port})
                    )
                log(f"replica {r} healthy at {ip}:{ports[r]}")
        if time.time() > deadline:
            log("startup timeout")
            cleanup(code=1)
        time.sleep(5)

    while True:
        for r, p in enumerate(children):
            if p.poll() is not None:
                log(f"replica {r} died (code {p.returncode})")
                cleanup(code=1)
        time.sleep(10)


if __name__ == "__main__":
    main()
