<h1 align="center">llm-ops</h1>

<p align="center">
  <b>Serve open LLMs on a Slurm cluster behind one OpenAI-compatible gateway.</b><br>
  No Kubernetes, no Docker, no root.
</p>

<p align="center">
  <a href="https://github.com/stibrew/llm-ops/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/stibrew/llm-ops/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: GPL v3+" src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-blue.svg">
  <img alt="Engines" src="https://img.shields.io/badge/engines-SGLang%20%7C%20vLLM-orange.svg">
  <img alt="Runtimes" src="https://img.shields.io/badge/containers-enroot%20%7C%20Singularity-lightgrey.svg">
</p>

<p align="center">
  <img src="assets/demo.gif" alt="llm-ops demo: render, submit, status, chat with Kimi-K3" width="800">
</p>

## Features

- **One endpoint for many models**: an nginx gateway routes on `"model"`, with an optional API key and
  per-model concurrency caps. `x-session-id` keeps a conversation on one replica for prefix-cache reuse.
- **Plain Slurm jobs**: every model is an `sbatch` script rendered from a YAML config, with no daemon or cluster
  admin needed. Single-node, multi-replica and multi-node (vLLM TP × PP) layouts are supported.
- **Rootless containers**: enroot or Singularity, with one shared read-only image per engine.
- **Monitoring included**: Prometheus and Grafana run in the gateway job. The dashboard covers TTFT, decode speed,
  KV and prefix cache, context fill, SLO goodput, HTTP errors, a deduced usage scenario and GPU health. Alert
  thresholds follow each model's SLO.
- **Tune with evidence**: benchmark sweeps pick the fastest variant that still meets the SLO and stays within a
  GSM8K accuracy budget.
- **Reproducible**: model revisions are pinned and weights are fetched once. Jobs never touch the network.

## How it works

```
client ──> nginx gateway (routes on "model", optional per-model cap, API key)
             ├─> model A (Slurm job, SGLang/vLLM)
             └─> model B (Slurm job)
           prometheus + grafana (gateway job) scrape every engine and GPU
```

Each engine job registers its replicas in `state/registry/`. The gateway watcher health-checks them and rewrites
nginx and Prometheus targets live, so models come and go without restarting the gateway.

## Monitoring

Prometheus and Grafana come up with the gateway. The dashboard is generated from `dlm/dashboard.py`.

<p align="center">
  <img src="assets/grafana.png" alt="Grafana dashboard: throughput, TTFT, KV cache and decode speed for Kimi-K3" width="800">
</p>

## Quick start

**1. Set up** (once per cluster)

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
ln -s sites/leonardo.env site.env          # site profile: runtime, $DLM_STORE, modules (omit for enroot + store/)
scripts/import-images.sh                   # enroot images -> store/images (Singularity: <name>.sif there instead)
scripts/download-weights.sh <org/model>@<sha>   # pinned, resumable; big models: sbatch it (see its header)
d=${DLM_STORE:-store}/datasets; mkdir -p $d && curl -L -o $d/gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl  # quality gate
```

`scripts/preflight.sh [image]` runs as a short GPU job. It reports a node's driver, GPU links, runtime and
network, and whether torch and Triton work in the image. `scripts/image-overlay.sh <image> <pip req>...` builds a
PYTHONPATH overlay that `ctr.sh` puts in front of an image's packages, to fix packaging bugs without a rebuild.

**2. Run**

```bash
./dlm.sh render stacks/b300-dgx.yaml       # writes state/jobs/*.sbatch, prints the sbatch commands
sbatch state/jobs/gateway.sbatch           # add --time=<walltime> if the stack sets no slurm.time
sbatch state/jobs/<model>.sbatch
./dlm.sh status                            # endpoints, replicas, ssh tunnel command
```

**3. Use**

```bash
curl http://<gateway>:18080/v1/chat/completions -H "Authorization: Bearer $(cat state/gateway/api_key)" \
  -H 'Content-Type: application/json' -d '{"model":"kimi-k3","messages":[{"role":"user","content":"hi"}]}'
```

Any OpenAI client works. Point `base_url` at `http://<gateway>:18080/v1`, or at `localhost` through the tunnel
that `dlm.sh status` prints. Grafana is on port 13000.

## Configuration

- **`configs/<model>-<gpu>.yaml`**: one model on one kind of GPU. It sets the engine, parallelism, context, KV
  dtype, speculative decoding, SLO and sweep grid.
- **`stacks/<gpu>-<site>.yaml`**: which models run together, plus Slurm settings and gateway ports.
  - The stack's `slurm:` block (partition, account, qos, reservation, time, time_min) applies to every job.
    `gateway.slurm` replaces it for the GPU-less gateway.
  - Older stacks set only a top-level `partition`/`node`.
  - Gateway state lives in `state/gateway/`, so only one stack runs at a time.

| stack | models |
|---|---|
| `b300-dgx` | DeepSeek-V4.1-Flash, Kimi-K2.7-Code (4 GPUs each), or Kimi-K3 (a whole 8×B300 node) |
| `a100-leonardo` | GLM-4.7 on two 4×A100 nodes (vLLM TP4 × PP2), MiMo-V2.6-Flash on one |

## Tune

```bash
./dlm.sh sweep configs/<model>.yaml stacks/<stack>.yaml   # variant grid from the config's sweep: block
sbatch state/sweeps/<model>/sweep.sbatch [--only <substring>]
./dlm.sh pick output/<run>                                 # re-score; winner in output/<run>/best.json
```

A variant qualifies only if all of these hold at ≥ `slo.min_users` users:

- every user keeps ≥ `slo.min_user_tok_s`;
- TTFT p95 stays ≤ `slo.ttft_p95_s`;
- GSM8K stays within `bench.quality.max_drop_pct` of the lossless reference. A lossy variant fails if there is
  no scored reference to compare against.

The winner is the qualifying variant with the highest output tok/s.

Load comes from the engine's own benchmark (`sglang.bench_serving` or `vllm bench serve`). GSM8K runs from the
host against the engine's API (`dlm/evals.py`) and needs the dataset from setup.

## Layout

| path | what |
|---|---|
| `configs/` | one file per model and GPU: engine, serving knobs, SLO, sweep grid |
| `stacks/` | which models run together, Slurm settings, gateway ports |
| `sites/` | site profiles (`site.env` symlink): container runtime, `$DLM_STORE`, modules, NCCL env |
| `dlm/` | renderer, gateway watcher, sweep runner, GSM8K eval, dashboard generator |
| `scripts/` | `ctr.sh` (enroot/Singularity runner), `serve.py` (in the engine container), `job-env.sh`, image import, weight download, overlay, preflight |
| `templates/` | nginx and njs router, Prometheus config, alert rules |
| `dashboards/` | Grafana dashboard (`python3 -m dlm.dashboard`) |
| `tests/` | `.venv/bin/pytest tests` (no GPU, network or weights needed) |
| `.githooks/` | pre-commit hook: the CI lint and license checks (`git config core.hooksPath .githooks`) |
| `assets/` | README images |
| `store/` (`$DLM_STORE`), `state/`, `tmp/`, `output/` | weights, images and datasets; runtime state and secrets; scratch; results (not in git) |

## Models

The code is GPL-3.0-or-later. The models are not: each keeps its own license, so check it before you serve one.

| model | config | license |
|---|---|---|
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | `deepseek-v4.1-flash-b300` | MIT |
| [Kimi-K2.7-Code](https://huggingface.co/moonshotai/Kimi-K2.7-Code) | `kimi-k2.7-code-b300` | Modified MIT ¹ |
| [Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) | `kimi-k3-b300` | Kimi K3 License ¹ |
| [MiMo-V2.6-Flash-RL](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL) | `mimo-v2.6-flash-b300`, `mimo-v2.6-flash-a100` | MIT |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `qwen3.8-27b-b300` | Apache-2.0 |
| [Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | `qwen3.8-flash-next-a100` | Qwen Community 1.0 |
| [GLM-4.7-FP8](https://huggingface.co/zai-org/GLM-4.7-FP8) | `glm-4.7-a100` | MIT |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | CI smoke test only | Apache-2.0 |

¹ If a product built on it has more than 100M monthly active users or more than US$20M monthly revenue, the
model's name must be shown prominently in its UI.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): set-up, the pre-commit hook, and conventions.

## License

Copyright (C) 2026 stibrew

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any
later version. It is distributed WITHOUT ANY WARRANTY. See [LICENSE](LICENSE) for the full text.

Models keep their own licenses (see [Models](#models)).
