# SPDX-License-Identifier: GPL-3.0-or-later
"""dlm CLI.

dlm render stacks/b300-dgx.yaml    write gateway + model sbatch scripts to state/jobs/
dlm sweep  configs/<model>.yaml stacks/<stack>.yaml
                                   write a benchmark sweep sbatch (Slurm settings from the stack)
dlm status                         gateway endpoint, registered replicas, health
dlm pick   output/<sweep-run>      re-score a finished sweep (e.g. after changing slo:)
"""

import json
import sys
import urllib.request

from . import GATEWAY, REGISTRY, ROOT


def submit(f):
    """sbatch command line for a rendered script; asks for a wall time unless the stack set one."""
    timed = "\n#SBATCH --time=" in f.read_text()
    return f"sbatch {'' if timed else '--time=<walltime> '}{f.relative_to(ROOT)}"


def cmd_render(stack):
    from .render import render_stack

    files, gpus, warnings = render_stack(stack)
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"Rendered ({gpus} GPUs total). Submit:")
    for f in files:
        print(f"  {submit(f)}")
    print(f"API key: {(GATEWAY / 'api_key').relative_to(ROOT)}   then: ./dlm.sh status")


def cmd_sweep(cfg, stack):
    from .config import load_yaml
    from .render import render_sweep, stack_slurm

    st = load_yaml(stack)
    f, variants, warn = render_sweep(cfg, stack_slurm(st), st.get("node"))
    if warn:
        print(f"WARNING: {warn}")
    ok = [v for v in variants if not v["errors"]]
    print(f"{len(variants)} variants ({len(variants) - len(ok)} skipped as invalid):")
    for v in variants:
        print(
            f"  {'skip ' if v['errors'] else '     '}{v['id']}{'  <- ' + '; '.join(v['errors']) if v['errors'] else ''}"
        )
    print(f"Submit:  {submit(f)}   [--only <substring>]")


def cmd_status():
    ep = GATEWAY / "endpoint.json"
    if ep.exists():
        e = json.loads(ep.read_text())
        print(
            f"gateway  job {e['job_id']} on {e['node']}\n  api        {e['api']}\n"
            f"  grafana    {e['grafana']}\n  prometheus {e['prometheus']}"
        )
        port = e["api"].rsplit(":", 1)[1].split("/")[0]
        gport = e["grafana"].rsplit(":", 1)[1]
        print(f"  tunnel     ssh -L {port}:{e['ip']}:{port} -L {gport}:{e['ip']}:{gport} <you>@<login-node>")
    else:
        print("gateway  not running (no state/gateway/endpoint.json)")
    print("replicas")
    for f in sorted(REGISTRY.glob("*.json")) if REGISTRY.exists() else []:
        r = json.loads(f.read_text())
        try:
            with urllib.request.urlopen(f"http://{r['ip']}:{r['port']}/health", timeout=3) as h:
                ok = h.status == 200
        except Exception:
            ok = False
        print(
            f"  {'UP  ' if ok else 'DOWN'} {r['served_name']:<24} {r['engine']:<7} {r['ip']}:{r['port']}  "
            f"job {r['job_id']} {r['node']} since {r['started']}"
        )


def cmd_pick(run_dir):
    from .sweep import score_run

    score_run(run_dir, verbose=True)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, args = sys.argv[1], sys.argv[2:]
    cmds = {"render": cmd_render, "sweep": cmd_sweep, "status": cmd_status, "pick": cmd_pick}
    if cmd not in cmds:
        sys.exit(f"unknown command {cmd!r}\n{__doc__}")
    cmds[cmd](*args)


if __name__ == "__main__":
    main()
