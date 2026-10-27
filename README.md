# llm-ops

Serve LLMs on a Slurm cluster behind one OpenAI-compatible gateway, with monitoring and benchmark sweeps.
No Kubernetes, Docker or root: containers run with enroot, everything lives in this directory.

```
client ──> nginx gateway (routes on "model", optional per-model cap, API key)
             ├─> model A (Slurm job, SGLang/vLLM)
             └─> model B (Slurm job)
           prometheus + grafana (gateway job) scrape every engine and GPU
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
scripts/import-images.sh                                    # container images -> store/images
HF_HOME=store/hf-cache .venv/bin/hf download <org/model> --revision <sha>   # weights, pinned
```

## Run

```bash
./dlm.sh render stacks/b300-pair.yaml        # writes state/jobs/*.sbatch
sbatch --time=<walltime> state/jobs/gateway.sbatch
sbatch --time=<walltime> state/jobs/<model>.sbatch
./dlm.sh status                              # endpoints, replicas, ssh tunnel command
```

```bash
curl http://<gateway>:18080/v1/chat/completions -H "Authorization: Bearer $(cat state/gateway/api_key)" \
  -H 'Content-Type: application/json' -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"hi"}]}'
```

`x-session-id: <id>` keeps a conversation on one replica (prefix-cache reuse) when a model has several.

## Tune

```bash
./dlm.sh sweep configs/<model>.yaml          # variant grid from the config's sweep: block
sbatch --time=<walltime> state/sweeps/<model>/sweep.sbatch [--only <substring>]
./dlm.sh pick output/<run>                   # re-score; winner in output/<run>/best.json
```

A variant wins with the highest output tok/s while every user keeps ≥ `slo.min_user_tok_s` and TTFT p95 ≤ `slo.ttft_p95_s`
at ≥ `slo.min_users` users, and GSM8K stays within `bench.quality.max_drop_pct` of the lossless reference.

## Layout

| path | what |
|---|---|
| `configs/` | one file per model: engine, serving knobs, SLO, sweep grid |
| `stacks/` | which models run together, node, gateway ports |
| `dlm/` | renderer, gateway watcher, sweep runner, dashboard generator |
| `scripts/` | `ctr.sh` (enroot runner), `serve.py` (in the engine container), `job-env.sh`, image import |
| `templates/` | nginx + njs router, Prometheus config and alerts |
| `dashboards/` | Grafana dashboard (`python3 -m dlm.dashboard`) |
| `store/`, `state/`, `tmp/`, `output/` | weights + images, runtime state + secrets, scratch, results (not in git) |
