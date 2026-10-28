# SPDX-License-Identifier: GPL-3.0-or-later
"""Gateway watcher: registry/*.json -> nginx.conf + /v1/models + Prometheus targets.

Runs on the host inside the gateway Slurm job (stdlib only). Every few seconds it health-checks
every registered replica, regenerates config from the healthy ones, and HUPs nginx on change.
    python3 -m dlm.gateway [--once]
"""

import json
import os
import re
import signal
import string
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import GATEWAY, REGISTRY, ROOT

STALE_AFTER_S = 600  # unhealthy registry entries older than this are deleted


def healthy(e):
    try:
        with urllib.request.urlopen(f"http://{e['ip']}:{e['port']}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def slug(name):
    return re.sub(r"[^A-Za-z0-9_]", "_", name)


def read_registry():
    entries = []
    for f in sorted(REGISTRY.glob("*.json")):
        try:
            e = json.loads(f.read_text())
            e["_file"] = f
            entries.append(e)
        except (OSError, ValueError):
            continue
    return entries


def render(settings, live):
    by_model = {}
    for e in live:
        by_model.setdefault(e["served_name"], []).append(e)

    upstreams, routes = [], []
    for name, eps in sorted(by_model.items()):
        cap = settings.get("models", {}).get(name, {}).get("max_concurrency")  # None = uncapped
        servers = "\n".join(f"        server {e['ip']}:{e['port']};" for e in eps)
        upstreams.append(
            f"    upstream up_{slug(name)} {{\n        hash $affinity consistent;\n"
            f"{servers}\n        keepalive 32;\n    }}"
        )
        routes.append(f"""        location = /_route/{name} {{
            internal;
            set $model_key {name};
{f"            limit_conn per_model {cap};" + chr(10) if cap else ""}            proxy_pass http://up_{slug(name)}$request_uri;
            proxy_http_version 1.1;
            proxy_set_header Connection "";
            proxy_set_header Host $host;
            proxy_buffering off;
            proxy_read_timeout 3600s;
            proxy_send_timeout 3600s;
        }}""")

    key = settings.get("api_key")
    auth_map = (
        f'    map $http_authorization $auth_ok {{\n        "Bearer {key}" 1;\n        default 0;\n    }}' if key else ""
    )
    auth_check = (
        '            if ($auth_ok = 0) { return 401 \'{"error":{"message":"missing or wrong API key"}}\'; }'
        if key
        else ""
    )

    tmpl = string.Template((ROOT / "templates" / "nginx.conf.tmpl").read_text())
    conf = tmpl.substitute(
        run=GATEWAY / "run",
        logs=GATEWAY / "logs",
        gateway=GATEWAY,
        templates=ROOT / "templates",
        port=settings["port"],
        auth_map=auth_map,
        auth_check=auth_check,
        upstreams="\n".join(upstreams),
        routes="\n".join(routes),
    )
    models = {
        "object": "list",
        "data": [
            {"id": n, "object": "model", "owned_by": "dlm", "replicas": len(eps), "engine": eps[0]["engine"]}
            for n, eps in sorted(by_model.items())
        ],
    }
    engines = [
        {
            "targets": [f"{e['ip']}:{e['port']}"],
            "labels": {
                "model": e["served_name"],
                "engine": e["engine"],
                "replica": str(e["replica"]),
                "slurm_job": str(e["job_id"]),
                "node": e["node"],
            },
        }
        for e in live
    ]
    gpus = {}
    for e in live:
        gpus[f"{e['ip']}:{e['metrics_port']}"] = {
            "model": e["served_name"],
            "node": e["node"],
            "slurm_job": str(e["job_id"]),
        }
    gpu_targets = [{"targets": [t], "labels": labels} for t, labels in sorted(gpus.items())]
    return {
        GATEWAY / "nginx.conf": conf,
        GATEWAY / "models.json": json.dumps(models, indent=1),
        GATEWAY / "targets" / "engines.json": json.dumps(engines, indent=1),
        GATEWAY / "targets" / "gpus.json": json.dumps(gpu_targets, indent=1),
    }


def write_if_changed(path, text):
    if path.exists() and path.read_text() == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.rename(path)  # atomic: readers never see a half-written file
    return True


def reload_nginx():
    pidfile = GATEWAY / "run" / "nginx.pid"
    try:
        os.kill(int(pidfile.read_text().strip()), signal.SIGHUP)
        return True
    except (OSError, ValueError):
        return False  # nginx not started yet; it reads the current file when it starts


def context_length(e):
    """Max context the engine reports (/v1/models max_model_len: SGLang and vLLM), or None."""
    try:
        with urllib.request.urlopen(f"http://{e['ip']}:{e['port']}/v1/models", timeout=3) as r:
            return json.load(r)["data"][0].get("max_model_len")
    except Exception:
        return None


ctx_cache = {}  # (ip, port, job_id) -> max_model_len; asked once per replica


def tick(pool, first_unhealthy):
    settings = json.loads((GATEWAY / "gateway.json").read_text())  # re-read: cap/key changes apply live
    entries = read_registry()
    ok = list(pool.map(healthy, entries))
    now = time.time()
    live = []
    for e, good in zip(entries, ok, strict=True):
        f = e.pop("_file")
        if good:
            first_unhealthy.pop(f, None)
            live.append(e)
        elif now - first_unhealthy.setdefault(f, now) > STALE_AFTER_S:
            f.unlink(missing_ok=True)
            first_unhealthy.pop(f, None)
            print(f"[gateway] removed stale {f.name}", flush=True)
    new = [e for e in live if (e["ip"], e["port"], e["job_id"]) not in ctx_cache]
    for e, n in zip(new, pool.map(context_length, new), strict=True):
        if n:
            ctx_cache[(e["ip"], e["port"], e["job_id"])] = n
    with counts_lock:
        gauges.clear()
        for e in live:
            labels = f'model="{e["served_name"]}",replica="{e["replica"]}",job="{e["job_id"]}"'
            if n := ctx_cache.get((e["ip"], e["port"], e["job_id"])):
                gauges.append(("dlm_model_context_length", labels, n))
            if e.get("startup_s") is not None:
                gauges.append(("dlm_replica_startup_seconds", labels, e["startup_s"]))
    changed = {p for p, text in render(settings, live).items() if write_if_changed(p, text)}
    if GATEWAY / "nginx.conf" in changed:
        names = sorted({e["served_name"] for e in live})
        print(
            f"[gateway] {time.strftime('%H:%M:%S')} routing {len(live)} replica(s): {names}"
            f"{' (reloaded nginx)' if reload_nginx() else ''}",
            flush=True,
        )


LOG_TAIL = re.compile(r'"([^"]*)" (\d{3})$')  # ... "<model>" <status> (log_format dlm)
counts, counts_lock = {}, threading.Lock()
gauges = []  # (name, labels, value) per live replica, refreshed every tick


def count_requests(log):
    """Follow nginx-access.log from its end (like tail -F) and count requests per (model, status)."""
    f, ino = None, None
    while True:
        try:
            st = log.stat()
            if f is None or st.st_ino != ino or st.st_size < f.tell():  # new, rotated or truncated
                if f:
                    f.close()
                f, ino = open(log), st.st_ino  # noqa: SIM115 - kept open while following
                if not counts:
                    f.seek(0, os.SEEK_END)  # don't count history from before this watcher started
            for line in f:
                if m := LOG_TAIL.search(line.rstrip("\n")):
                    key = (m.group(1) or "none", m.group(2))
                    with counts_lock:
                        counts[key] = counts.get(key, 0) + 1
        except OSError:
            pass
        time.sleep(2)


class Metrics(BaseHTTPRequestHandler):
    def do_GET(self):
        with counts_lock:
            rows, gs = sorted(counts.items()), list(gauges)
        body = "# TYPE dlm_gateway_requests_total counter\n" + "".join(
            f'dlm_gateway_requests_total{{model="{m}",code="{c}"}} {n}\n' for (m, c), n in rows
        )
        body += "".join(f"{name}{{{labels}}} {v}\n" for name, labels, v in gs)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *a):
        pass


def main():
    for d in ("run", "logs", "targets"):
        (GATEWAY / d).mkdir(parents=True, exist_ok=True)
    REGISTRY.mkdir(parents=True, exist_ok=True)
    port = json.loads((GATEWAY / "gateway.json").read_text()).get("metrics_port")
    if port and "--once" not in sys.argv:
        threading.Thread(target=count_requests, args=(GATEWAY / "logs" / "nginx-access.log",), daemon=True).start()
        srv = ThreadingHTTPServer(("0.0.0.0", port), Metrics)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"[gateway] request metrics on :{port}", flush=True)
    first_unhealthy = {}
    with ThreadPoolExecutor(16) as pool:
        tick(pool, first_unhealthy)
        if "--once" in sys.argv:
            return
        while True:
            time.sleep(5)
            tick(pool, first_unhealthy)


if __name__ == "__main__":
    main()
