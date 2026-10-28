# llm-ops

Serve LLMs on a Slurm cluster behind one OpenAI-compatible gateway, with monitoring and benchmark sweeps.
No Kubernetes, Docker or root: containers run with enroot or Singularity; code and state live in this directory,
weights and images in `$DLM_STORE` (default `store/`).

```
client ──> nginx gateway (routes on "model", optional per-model cap, API key)
             ├─> model A (Slurm job, SGLang/vLLM)
             └─> model B (Slurm job)
           prometheus + grafana (gateway job) scrape every engine and GPU
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
ln -s sites/leonardo.env site.env          # site profile: runtime, $DLM_STORE, modules (omit for enroot + store/)
scripts/import-images.sh                   # enroot images -> store/images (Singularity: <name>.sif there instead)
scripts/download-weights.sh <org/model>@<sha>   # pinned, resumable; big models: sbatch it (see its header)
d=${DLM_STORE:-store}/datasets; mkdir -p $d && curl -L -o $d/gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl  # quality gate
```

`scripts/preflight.sh [image]` (submit it as a short GPU job) reports a node's driver, GPU links, runtime and
network, and whether torch/Triton work in the image. `scripts/image-overlay.sh <image> <pip req>...` builds a
PYTHONPATH overlay that `ctr.sh` puts in front of an image's packages, to fix packaging bugs without a rebuild.

## Run

```bash
./dlm.sh render stacks/leonardo.yaml         # writes state/jobs/*.sbatch, prints the sbatch commands
sbatch state/jobs/gateway.sbatch             # --time=<walltime> if the stack sets no slurm.time
sbatch state/jobs/<model>.sbatch
./dlm.sh status                              # endpoints, replicas, ssh tunnel command
```

A stack's `slurm:` block (partition, account, qos, reservation, time, time_min) applies to every job; `gateway.slurm`
replaces it for the GPU-less gateway. `stacks/leonardo.yaml` runs GLM-4.7 on two nodes (vLLM TP4 x PP2 over
`slurm.nodes`) and Qwen3.8-Flash-Next on one; `stacks/b300-pair.yaml` is the older single-cluster form
(top-level `partition`/`node`). Gateway state is `state/gateway/`, so one stack runs at a time.

```bash
curl http://<gateway>:18080/v1/chat/completions -H "Authorization: Bearer $(cat state/gateway/api_key)" \
  -H 'Content-Type: application/json' -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"hi"}]}'
```

`x-session-id: <id>` keeps a conversation on one replica (prefix-cache reuse) when a model has several.

## Tune

```bash
./dlm.sh sweep configs/<model>.yaml stacks/<stack>.yaml   # variant grid from the config's sweep: block
sbatch state/sweeps/<model>/sweep.sbatch [--only <substring>]
./dlm.sh pick output/<run>                   # re-score; winner in output/<run>/best.json
```

A variant wins with the highest output tok/s while every user keeps ≥ `slo.min_user_tok_s` and TTFT p95 ≤ `slo.ttft_p95_s`
at ≥ `slo.min_users` users, and GSM8K stays within `bench.quality.max_drop_pct` of the lossless reference
(lossy variants fail without a scored reference). Load comes from the engine's own benchmark (`sglang.bench_serving`
/ `vllm bench serve`); GSM8K runs from the host against the engine's API (`dlm/evals.py`, needs the dataset above).
Alert thresholds (`state/gateway/alerts.yml`) follow each config's `slo.ttft_p95_s`.

## Layout

| path | what |
|---|---|
| `configs/` | one file per model: engine, serving knobs, SLO, sweep grid |
| `stacks/` | which models run together, Slurm settings, gateway ports |
| `sites/` | site profiles (`site.env` symlink): container runtime, `$DLM_STORE`, modules, NCCL env |
| `dlm/` | renderer, gateway watcher, sweep runner, GSM8K eval, dashboard generator |
| `scripts/` | `ctr.sh` (enroot/Singularity runner), `serve.py` (in the engine container), `job-env.sh`, image import, weight download, overlay, preflight |
| `templates/` | nginx + njs router, Prometheus config and alert rules |
| `tests/` | `.venv/bin/pytest tests` (no GPU, network or weights needed) |
| `dashboards/` | Grafana dashboard (`python3 -m dlm.dashboard`) |
| `store/` (`$DLM_STORE`), `state/`, `tmp/`, `output/` | weights, images, datasets; runtime state + secrets; scratch; results (not in git) |
