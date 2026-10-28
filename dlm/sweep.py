# SPDX-License-Identifier: GPL-3.0-or-later
"""Benchmark sweep runner - runs on the host inside the sweep Slurm job (stdlib only).

For each variant: start the engine (not registered with the gateway), run the engine's own serving benchmark
(sglang.bench_serving / vllm bench serve) at every concurrency level and the evals in dlm/evals.py, stop it,
record everything.
Then score: a variant qualifies if it meets the SLO at >= min_users and passes the quality gate;
the winner has the highest output throughput at any concurrency where the SLO still holds.

    python3 -m dlm.sweep state/sweeps/<model>/plan.json [--only <substring>] [--skip-quality]
"""

import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import IMAGES, OUTPUT, ROOT
from .evals import EVALS


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw).stdout.strip()


def container(image, cmd, gpus=False):
    """Command line running `cmd` in an enroot container (scripts/ctr.sh), our env forced over the image's."""
    return (
        [f"{ROOT}/scripts/ctr.sh", str(image)]
        + (["--gpus"] if gpus else [])
        + ["env"]
        + shlex.split(os.environ["DLM_ENV"])
        + cmd
    )


def provenance(plan):
    git = {
        "commit": sh(f"git -C {ROOT} rev-parse HEAD 2>/dev/null") or None,
        "dirty": bool(sh(f"git -C {ROOT} status --porcelain 2>/dev/null")),
    }
    images = {}
    for name, p in IMAGES.items():
        lock = p.with_suffix(".json")  # written by scripts/import-images.sh
        images[name] = json.loads(lock.read_text()) if lock.exists() else {"path": str(p)}
    cfg = plan["base_config"]
    return {
        "git": git,
        "images": images,
        "model": cfg["model"],
        "revision": cfg["revision"],
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "node": socket.gethostname(),
        "gpus": sh("nvidia-smi --query-gpu=index,name,uuid,driver_version --format=csv,noheader").splitlines(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def start_server(spec, vdir):
    spec = dict(spec, log_dir=str(vdir), ready_file=str(vdir / "ready.json"))
    (vdir / "spec.json").write_text(json.dumps(spec, indent=1))
    (vdir / "cmd.txt").write_text(" ".join(spec["cmd"]) + "\n")
    cmd = container(
        IMAGES[spec["engine"]], [f"DLM_SPEC={vdir / 'spec.json'}", "python3", f"{ROOT}/scripts/serve.py"], gpus=True
    )  # serve.py uses the first tp*replicas of the job's GPUs
    return subprocess.Popen(cmd, stdout=open(vdir / "serve.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)


def wait_ready(proc, vdir, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if (vdir / "ready.json").exists():
            return json.loads((vdir / "ready.json").read_text())
        if proc.poll() is not None:
            return None
        time.sleep(10)
    return None


def stop_server(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)  # ctr.sh execs, so serve.py gets it and stops the engine
        try:
            proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    time.sleep(15)  # let the driver release GPU memory before the next variant


def bench_cmd(cfg, port, c, n, out):
    """The engine's own serving benchmark: random prompts, fixed concurrency, results appended to `out` (jsonl)."""
    b = cfg["bench"]
    args = f"--base-url http://127.0.0.1:{port} --dataset-name random --random-range-ratio 0.5 --seed 1".split()
    args += ["--model", cfg["served_name"], "--tokenizer", cfg["_snapshot"], "--num-prompts", str(n)]
    args += ["--max-concurrency", str(c), "--random-input-len", str(b["input_len"])]
    args += ["--random-output-len", str(b["output_len"])]
    if cfg["engine"] == "sglang":
        return ["python3", "-m", "sglang.bench_serving", "--backend", "sglang-oai", *args, "--output-file", str(out)]
    # vLLM: the same /v1/completions load, ignoring EOS as bench_serving does by default, with p95 TTFT reported.
    args += ["--ignore-eos", "--percentile-metrics", "ttft,tpot,itl", "--metric-percentiles", "50,95,99"]
    args += ["--save-result", "--append-result", "--result-dir", str(out.parent), "--result-filename", out.name]
    if "--trust-remote-code" in ((cfg["serving"].get("extra_args") or {}).get("vllm") or []):
        args += ["--trust-remote-code"]  # the tokenizer may need it too
    return ["vllm", "bench", "serve", "--backend", "openai", "--endpoint", "/v1/completions", *args]


def perf_level(c, r):
    """One bench result (sglang.bench_serving or vllm bench serve keys) -> the fields score_run uses."""
    return {
        "concurrency": c,
        "output_tok_s": r.get("output_throughput"),
        "total_tok_s": r.get("total_throughput", r.get("total_token_throughput")),
        "ttft_p95_s": (r.get("p95_ttft_ms") or r.get("p99_ttft_ms") or 0) / 1000,
        "ttft_median_s": (r.get("median_ttft_ms") or 0) / 1000,
        "user_tok_s": 1000 / r["median_tpot_ms"] if r.get("median_tpot_ms") else None,
        "completed": r.get("completed"),
        "accept_length": r.get("accept_length", r.get("spec_decode_acceptance_length")),
    }


def run_perf(cfg, port, vdir):
    b = cfg["bench"]
    out = vdir / "perf.jsonl"
    levels = []
    for c in b["concurrency"]:
        n = max(32, c * b.get("prompts_per_level", 8))
        before = len(out.read_text().splitlines()) if out.exists() else 0  # vllm writes no trailing newline
        log = subprocess.run(
            container(IMAGES[cfg["engine"]], bench_cmd(cfg, port, c, n, out)), capture_output=True, text=True
        )
        (vdir / f"bench_c{c}.log").write_text(log.stdout + log.stderr)
        rows = [r for r in out.read_text().splitlines()[before:] if r.strip()] if out.exists() else []
        if not rows:
            levels.append({"concurrency": c, "error": "benchmark produced no result"})
            continue
        levels.append(perf_level(c, json.loads(rows[-1])))
    return levels


def run_quality(cfg, port, vdir):
    """Evals run here on the host against the engine's OpenAI API (dlm/evals.py), the same for every engine."""
    q = cfg["bench"].get("quality") or {}
    scores = {}
    for ev in q.get("evals", []):
        if ev not in EVALS:
            print(f"[sweep] unknown eval {ev}; known: {sorted(EVALS)}", flush=True)
            scores[ev] = None
            continue
        try:
            scores[ev] = EVALS[ev](
                f"http://127.0.0.1:{port}",
                cfg["served_name"],
                num_examples=q.get("num_examples", 200),
                extra_args=q.get("extra_args", []),
                log=vdir / f"eval_{ev}.jsonl",
            )
        except (OSError, ValueError) as e:  # e.g. dataset missing, bad extra_args
            print(f"[sweep] eval {ev} failed: {e}", flush=True)
            scores[ev] = None
    return scores


def is_reference(cfg):
    s = cfg["serving"]
    return s.get("kv_cache_dtype", "auto") == "auto" and not (s.get("speculative") or {}).get("enabled")


def score_run(run_dir, verbose=False):
    run_dir = Path(run_dir)
    results = [json.loads(f.read_text()) for f in sorted(run_dir.glob("*/result.json"))]
    if not results:
        print("no results")
        return None
    slo = results[0]["config"]["slo"]
    gate = results[0]["config"]["bench"].get("quality", {}).get("max_drop_pct", 1.0)
    refs = [
        r
        for r in results
        if is_reference(r["config"]) and r.get("quality") and all(v is not None for v in r["quality"].values())
    ]
    ref = max(refs, key=lambda r: sum(r["quality"].values())) if refs else None

    rows = []
    for r in results:
        perf = [lv for lv in r.get("perf", []) if lv.get("user_tok_s")]
        ok_levels = [
            lv
            for lv in perf
            if lv["concurrency"] >= slo["min_users"]
            and lv["user_tok_s"] >= slo["min_user_tok_s"]
            and lv["ttft_p95_s"] <= slo["ttft_p95_s"]
        ]
        # The SLO must hold at the first measured level with >= min_users.
        at_min = min((lv["concurrency"] for lv in perf if lv["concurrency"] >= slo["min_users"]), default=None)
        min_level = [lv for lv in ok_levels if lv["concurrency"] == at_min]
        q_ok, drops = True, {}
        if ref and r.get("quality"):
            for ev, ref_score in ref["quality"].items():
                s = r["quality"].get(ev)
                drops[ev] = None if s is None else round(100 * (ref_score - s) / ref_score, 2)
                if s is None or drops[ev] > gate:
                    q_ok = False
        elif not is_reference(r["config"]):
            q_ok = False  # a lossy variant qualifies only when compared against a scored reference
        best = max(ok_levels, key=lambda lv: lv["output_tok_s"]) if ok_levels else None
        rows.append(
            {
                "id": r["id"],
                "status": r["status"],
                "slo_ok": bool(min_level),
                "quality_ok": q_ok,
                "drops_pct": drops,
                "best_level": best,
                "score": best["output_tok_s"] if (best and min_level and q_ok) else 0,
                "config": r["config"],
            }
        )
    rows.sort(key=lambda x: -x["score"])
    winner = rows[0] if rows[0]["score"] > 0 else None

    lines = [
        f"# Sweep {run_dir.name}",
        "",
        f"SLO: >= {slo['min_user_tok_s']} tok/s per user, TTFT p95 <= {slo['ttft_p95_s']} s, "
        f"at >= {slo['min_users']} users. "
        f"Quality gate: <= {gate}% drop vs reference ({ref['id'] if ref else 'none'}).",
        "",
        "| variant | status | SLO | quality | best concurrency | output tok/s | user tok/s | TTFT p95 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for x in rows:
        b = x["best_level"] or {}
        lines.append(
            f"| {x['id']} | {x['status']} | {'ok' if x['slo_ok'] else 'fail'} "
            f"| {'ok' if x['quality_ok'] else 'fail'} {x['drops_pct'] or ''} | {b.get('concurrency', '-')} "
            f"| {round(b['output_tok_s']) if b else '-'} | {round(b['user_tok_s'], 1) if b else '-'} "
            f"| {round(b['ttft_p95_s'], 2) if b else '-'} |"
        )
    lines += ["", f"**Winner: {winner['id']}**" if winner else "**No variant met the SLO and quality gate.**"]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")
    if winner:
        best = {"engine": winner["config"]["engine"], "serving": winner["config"]["serving"]}
        (run_dir / "best.json").write_text(json.dumps(best, indent=1))
    if verbose:
        print("\n".join(lines))
    return winner


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    skip_quality = "--skip-quality" in sys.argv
    run_dir = OUTPUT / f"{time.strftime('%Y%m%d-%H%M')}_{plan['name']}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(json.dumps(provenance(plan), indent=1))
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"[sweep] results -> {run_dir}", flush=True)

    for v in plan["variants"]:
        if v["errors"] or (only and only not in v["id"]):
            continue
        vdir = run_dir / v["id"]
        vdir.mkdir()
        cfg = dict(
            v["config"],
            _snapshot=v["spec"]["cmd"][v["spec"]["cmd"].index("--model-path") + 1]
            if "--model-path" in v["spec"]["cmd"]
            else v["spec"]["cmd"][2],
        )
        result = {"id": v["id"], "config": v["config"], "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        print(f"[sweep] {v['id']}: starting {cfg['engine']}", flush=True)
        t0 = time.time()
        proc = start_server(v["spec"], vdir)
        ready = wait_ready(proc, vdir, v["spec"]["startup_timeout_s"])
        if not ready:
            result.update(status="failed_to_start")
            print(f"[sweep] {v['id']}: failed to start, see {vdir}/serve.log", flush=True)
        else:
            port = ready["ports"][0]
            result["startup_s"] = round(time.time() - t0)
            result["perf"] = run_perf(cfg, port, vdir)
            result["quality"] = {} if skip_quality else run_quality(cfg, port, vdir)
            result["status"] = "ok"
            print(f"[sweep] {v['id']}: done ({result['startup_s']}s startup) quality={result['quality']}", flush=True)
        stop_server(proc)
        result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (vdir / "result.json").write_text(json.dumps(result, indent=1))
        score_run(run_dir)  # keep summary.md current while the sweep runs
    winner = score_run(run_dir, verbose=True)
    print(f"[sweep] finished. Winner: {winner['id'] if winner else 'none'} -> {run_dir}/best.json", flush=True)


if __name__ == "__main__":
    main()
