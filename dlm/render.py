# SPDX-License-Identifier: GPL-3.0-or-later
"""Render a stack (or a sweep) into ready-to-submit sbatch scripts under state/."""

import json
import os
import secrets
import string

from . import GATEWAY, IMAGES, JOBS, ROOT, STATE
from .config import load_yaml, snapshot_path, sweep_variants, validate
from .engine import build_cmd


def _write(path, text, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    os.chmod(path, mode)


def _sbatch_header(name, slurm, node, gpus=0, cpus=8, mem="32G", ntasks=1, nodes=1):
    """slurm: the stack's slurm block (partition, and optionally account, qos, reservation, time, time_min)."""
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=dlm-{name}",
        f"#SBATCH --partition={slurm['partition']}",
        f"#SBATCH --nodes={nodes}",
        f"#SBATCH --ntasks-per-node={ntasks}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={mem}",
        f"#SBATCH --output={STATE}/logs/%x-%j.out",
    ]
    for key in ("account", "qos", "reservation", "time", "time_min"):
        if slurm.get(key):
            lines.append(f"#SBATCH --{key.replace('_', '-')}={slurm[key]}")
    if gpus:
        lines.append(f"#SBATCH --gres=gpu:{gpus}")
    if node:
        lines.append(f"#SBATCH --nodelist={node}")
    if not slurm.get("time"):
        lines.append("# Wall time is yours: sbatch --time=... <this file>")
    return "\n".join(lines) + f"\nset -euo pipefail\nsource {ROOT}/scripts/job-env.sh\ncd {ROOT}\n"


def stack_slurm(stack):
    """The stack's slurm block; older stacks only set top-level partition/node."""
    return stack.get("slurm") or {"partition": stack["partition"]}


def serve_spec(cfg, base_port, register=True, ready_file=None):
    return {
        "name": cfg["name"],
        "served_name": cfg["served_name"],
        "engine": cfg["engine"],
        "tp": cfg["serving"]["tp"],
        "pp": cfg["serving"].get("pp", 1),
        "nnodes": cfg["slurm"].get("nodes", 1),
        "replicas": cfg["serving"].get("replicas", 1),
        "cmd": build_cmd(cfg),
        "base_port": base_port,
        "register": register,
        "ready_file": ready_file,
        "registry_dir": str(STATE / "registry"),
        "log_dir": str(STATE / "logs"),
        "startup_timeout_s": cfg.get("startup_timeout_s", 3600),
        "env": cfg.get("env", {}),
    }


def check_weights(cfg):
    p = snapshot_path(cfg)
    index = p / "model.safetensors.index.json"
    needed = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    missing = [f for f in needed if not (p / f).exists()]
    if missing:
        return f"{cfg['name']}: {len(missing)}/{len(needed)} weight files missing in {p} (download incomplete?)"
    return None


def render_model(cfg, slurm, node, base_port):
    errors = validate(cfg)
    if errors:
        raise SystemExit(f"{cfg['name']}: " + "; ".join(errors))
    spec_path = JOBS / f"{cfg['name']}.json"
    _write(spec_path, json.dumps(serve_spec(cfg, base_port), indent=1))
    s = cfg["slurm"]
    nodes = s.get("nodes", 1)
    body = _sbatch_header(cfg["name"], slurm, node, s["gpus"], s["cpus"], s["mem"], nodes=nodes)
    body += f"export DLM_SPEC={spec_path}\n"
    run = (
        f"{ROOT}/scripts/ctr.sh {IMAGES[cfg['engine']]} --gpus \\\n"
        f"  env $DLM_ENV DLM_SPEC=$DLM_SPEC python3 {ROOT}/scripts/serve.py\n"
    )
    if nodes == 1:
        body += f"# One container on all of the job's GPUs; serve.py slices them per replica.\nexec {run}"
    else:
        body += f"""# One container per node; rank 0 serves the API, the others run headless engine workers.
DLM_ENV+=" DLM_MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)"
exec srun --ntasks-per-node=1 --cpus-per-task={s["cpus"]} --gres=gpu:{s["gpus"]} --kill-on-bad-exit=1 \\
  {run}"""
    _write(JOBS / f"{cfg['name']}.sbatch", body, 0o755)
    return JOBS / f"{cfg['name']}.sbatch"


def render_alerts(cfgs):
    """Alert rules with one TTFT rule per model at its own SLO (the engine metrics carry our `model` target label)."""
    p95 = (
        'histogram_quantile(0.95, sum by (le, model) (rate({e}:time_to_first_token_seconds_bucket{{model="{m}"}}[5m])))'
    )
    rules = []
    for c in cfgs:
        name, limit = c["served_name"], (c.get("slo") or {}).get("ttft_p95_s", 2.0)
        expr = "\n          or\n".join(
            f"          {p95.format(e=e, m=name)}\n            > {limit}" for e in ("sglang", "vllm")
        )
        rules.append(
            f"      - alert: TTFTp95High\n        expr: |\n{expr}\n        for: 5m\n"
            f"        labels:\n          model: {name}\n"
            f'        annotations:\n          summary: "{name} TTFT p95 above its {limit} s SLO"'
        )
    tmpl = string.Template((ROOT / "templates" / "alerts.yml.tmpl").read_text())
    return tmpl.substitute(ttft_rules="\n".join(rules))


def render_gateway(stack, cfgs):
    g = stack["gateway"]
    key_file = GATEWAY / "api_key"
    key = None
    if g.get("api_key"):
        key = key_file.read_text().strip() if key_file.exists() else secrets.token_urlsafe(24)
        _write(key_file, key + "\n", 0o600)
    gf_pw_file = GATEWAY / "grafana_admin_password"
    gf_pw = gf_pw_file.read_text().strip() if gf_pw_file.exists() else secrets.token_urlsafe(12)
    _write(gf_pw_file, gf_pw + "\n", 0o600)
    settings = {
        "port": g["port"],
        "metrics_port": g.get("metrics_port", g["prometheus_port"] + 1),  # watcher's request counters
        "api_key": key,
        "models": {
            c["served_name"]: {"max_concurrency": (c.get("gateway") or {}).get("max_concurrency")} for c in cfgs
        },
    }
    _write(GATEWAY / "gateway.json", json.dumps(settings, indent=1), 0o600)

    _write(GATEWAY / "alerts.yml", render_alerts(cfgs))
    prom = string.Template((ROOT / "templates" / "prometheus.yml.tmpl").read_text())
    _write(
        GATEWAY / "prometheus.yml",
        prom.substitute(
            root=ROOT, gateway=GATEWAY, prometheus_port=g["prometheus_port"], metrics_port=settings["metrics_port"]
        ),
    )
    _write(
        GATEWAY / "grafana" / "provisioning" / "datasources" / "prometheus.yaml",
        f"""apiVersion: 1
datasources:
  - name: Prometheus
    uid: prometheus
    type: prometheus
    url: http://127.0.0.1:{g["prometheus_port"]}
    isDefault: true
""",
    )
    _write(
        GATEWAY / "grafana" / "provisioning" / "dashboards" / "dlm.yaml",
        f"""apiVersion: 1
providers:
  - name: dlm
    type: file
    options:
      path: {ROOT}/dashboards
""",
    )
    for d in ("plugins", "data", "logs", "provisioning/alerting", "provisioning/plugins"):
        (GATEWAY / "grafana" / d).mkdir(parents=True, exist_ok=True)

    # The gateway needs no GPU; it may run elsewhere (gateway.slurm), e.g. a free serial partition.
    gw_slurm = g.get("slurm") or stack_slurm(stack)
    gw_node = stack.get("node") if "slurm" not in g else g.get("node")
    body = _sbatch_header("gateway", gw_slurm, gw_node, cpus=g.get("cpus", 8), mem=g.get("mem", "32G"))
    body += f"""G={GATEWAY}
for p in {g["port"]} {g["prometheus_port"]} {g["grafana_port"]}; do
  if (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null; then echo "port $p already in use on $(hostname)"; exit 1; fi
done
python3 -m dlm.gateway --once        # write nginx.conf before nginx starts
trap 'kill $(jobs -p) 2>/dev/null' EXIT

$ROOT/scripts/ctr.sh {IMAGES["nginx"]} \\
  /usr/sbin/nginx -c $G/nginx.conf -g 'daemon off;' &
$ROOT/scripts/ctr.sh {IMAGES["prometheus"]} \\
  /bin/prometheus --config.file=$G/prometheus.yml --storage.tsdb.path=$G/prometheus-data \\
  --storage.tsdb.retention.time=7d --web.listen-address=:{g["prometheus_port"]} --web.enable-lifecycle &
$ROOT/scripts/ctr.sh {IMAGES["grafana"]} env \\
  GF_SERVER_HTTP_PORT={g["grafana_port"]} GF_PATHS_DATA=$G/grafana/data GF_PATHS_LOGS=$G/grafana/logs \\
  GF_PATHS_PLUGINS=$G/grafana/plugins GF_PATHS_PROVISIONING=$G/grafana/provisioning \\
  GF_SECURITY_ADMIN_PASSWORD=$(cat $G/grafana_admin_password) GF_AUTH_ANONYMOUS_ENABLED=true \\
  GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer GF_ANALYTICS_REPORTING_ENABLED=false GF_ANALYTICS_CHECK_FOR_UPDATES=false \\
  GF_PLUGINS_PREINSTALL_DISABLED=true \\
  GF_DASHBOARDS_DEFAULT_HOME_DASHBOARD_PATH={ROOT}/dashboards/dlm.json /run.sh &

IP=$(python3 -c "import socket;s=socket.socket(2,2);s.connect(('10.255.255.255',1));print(s.getsockname()[0])")
cat > $G/endpoint.json <<EOF
{{"node": "$(hostname)", "ip": "$IP", "job_id": "$SLURM_JOB_ID",
 "api": "http://$IP:{g["port"]}/v1", "grafana": "http://$IP:{g["grafana_port"]}",
 "prometheus": "http://$IP:{g["prometheus_port"]}"}}
EOF
echo "gateway on $(hostname) ($IP): api :{g["port"]}  grafana :{g["grafana_port"]}  prometheus :{g["prometheus_port"]}"
python3 -m dlm.gateway               # foreground: registry -> nginx/prometheus, forever
"""
    _write(JOBS / "gateway.sbatch", body, 0o755)
    return JOBS / "gateway.sbatch"


def render_stack(stack_path):
    stack = load_yaml(stack_path)
    # an entry is a config path, or {config: <path>, node: <name|null>} to place it apart (null = any free node)
    entries = [d if isinstance(d, dict) else {"config": d} for d in stack["deployments"]]
    cfgs = [load_yaml(e["config"]) for e in entries]
    gpus = sum(c["slurm"]["gpus"] * c["slurm"].get("nodes", 1) for c in cfgs)
    base_ports = iter(range(30000, 40000, 1000))  # each deployment gets its own port range
    out = [render_gateway(stack, cfgs)]
    warnings = [w for w in (check_weights(c) for c in cfgs) if w]
    for e, c in zip(entries, cfgs, strict=True):
        out.append(render_model(c, stack_slurm(stack), e.get("node", stack.get("node")), next(base_ports)))
    return out, gpus, warnings


def render_sweep(cfg_path, slurm, node=None):
    cfg = load_yaml(cfg_path)
    variants = sweep_variants(cfg)
    d = STATE / "sweeps" / cfg["name"]
    plan = {"name": cfg["name"], "base_config": cfg, "variants": []}
    for v in variants:
        rf = str(d / f"{v['id']}.ready")
        plan["variants"].append(
            {
                "id": v["id"],
                "errors": v["errors"],
                "config": v["config"],
                "spec": serve_spec(v["config"], 31000, register=False, ready_file=rf) if not v["errors"] else None,
            }
        )
    _write(d / "plan.json", json.dumps(plan, indent=1, default=str))
    s = cfg["slurm"]
    max_gpus = max([s["gpus"]] + [v["config"]["serving"]["tp"] for v in variants if not v["errors"]])
    body = _sbatch_header(f"sweep-{cfg['name']}", slurm, node, max_gpus, s["cpus"], s["mem"])
    body += f'python3 -m dlm.sweep {d}/plan.json "$@"\n'
    _write(d / "sweep.sbatch", body, 0o755)
    return d / "sweep.sbatch", variants, check_weights(cfg)
