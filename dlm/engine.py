# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate the engine-neutral `serving:` block into SGLang / vLLM command lines.

The returned argv contains the literal placeholder {PORT}; serve.py fills it per replica. Multi-node vLLM
commands also carry {NODE_RANK} and {MASTER_ADDR}, filled per node (non-zero ranks add --headless).
"""

import json

from .config import snapshot_path


def build_cmd(cfg):
    return {"sglang": _sglang, "vllm": _vllm}[cfg["engine"]](cfg)


def _sglang(cfg):
    s = cfg["serving"]
    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(snapshot_path(cfg)),
        "--served-model-name",
        cfg["served_name"],
        "--host",
        "0.0.0.0",
        "--port",
        "{PORT}",
        "--tp",
        str(s["tp"]),
        "--context-length",
        str(s["context_length"]),
        "--mem-fraction-static",
        str(s.get("mem_fraction", 0.85)),
        "--chunked-prefill-size",
        str(s["chunked_prefill_tokens"]),
        "--enable-metrics",
    ]
    if s.get("ep"):
        cmd += ["--ep-size", str(s["ep"])]
    if s.get("kv_cache_dtype", "auto") == "fp8":
        cmd += ["--kv-cache-dtype", "fp8_e4m3"]
    if not s.get("prefix_cache", True):
        cmd += ["--disable-radix-cache"]
    if s.get("cpu_kv_offload"):
        cmd += ["--enable-hierarchical-cache", "--hicache-ratio", str(s.get("cpu_kv_offload_ratio", 2))]
    spec = s.get("speculative") or {}
    if spec.get("enabled"):
        if spec.get("method") == "dspark":
            cmd += [
                "--speculative-algorithm",
                "DSPARK",
                "--speculative-dspark-block-size",
                str(spec.get("block_size", 5)),
            ]
        elif spec.get("method") == "dflash":  # separate drafter shipped inside the checkpoint (e.g. MiMo dflash/)
            cmd += [
                "--speculative-algorithm",
                "DFLASH",
                "--speculative-draft-model-path",
                str(snapshot_path(cfg) / spec.get("draft_subdir", "dflash")),
                "--speculative-num-draft-tokens",
                str(spec.get("num_tokens", 8)),
            ]
        else:  # mtp / eagle: draft from the checkpoint's own MTP head
            n = spec.get("num_tokens", 3)
            cmd += [
                "--speculative-algorithm",
                "EAGLE",
                "--speculative-num-steps",
                str(n),
                "--speculative-eagle-topk",
                "1",
                "--speculative-num-draft-tokens",
                str(n + 1),
            ]
    return cmd + list((s.get("extra_args") or {}).get("sglang", []))


def _vllm(cfg):
    s = cfg["serving"]
    cmd = [
        "vllm",
        "serve",
        str(snapshot_path(cfg)),
        "--served-model-name",
        cfg["served_name"],
        "--host",
        "0.0.0.0",
        "--port",
        "{PORT}",
        "--tensor-parallel-size",
        str(s["tp"]),
        "--max-model-len",
        str(s["context_length"]),
        "--gpu-memory-utilization",
        str(s.get("mem_fraction", 0.85)),
        "--max-num-batched-tokens",
        str(s["chunked_prefill_tokens"]),
    ]
    if s.get("load_strategy"):  # e.g. prefetch: page-cache the shards in parallel (network filesystems)
        cmd += ["--safetensors-load-strategy", s["load_strategy"]]
    if s.get("pp", 1) > 1:
        cmd += ["--pipeline-parallel-size", str(s["pp"])]
    nodes = cfg["slurm"].get("nodes", 1)
    if nodes > 1:  # vLLM's own multi-node launcher (no Ray): one process tree per node
        cmd += ["--nnodes", str(nodes), "--node-rank", "{NODE_RANK}", "--master-addr", "{MASTER_ADDR}"]
    if s.get("ep"):
        cmd += ["--enable-expert-parallel"]
    if s.get("kv_cache_dtype", "auto") == "fp8":
        cmd += ["--kv-cache-dtype", "fp8"]
    if not s.get("prefix_cache", True):
        cmd += ["--no-enable-prefix-caching"]
    if s.get("cpu_kv_offload"):
        cmd += ["--kv-offloading-size", str(s.get("cpu_kv_offload_gb", 200)), "--kv-offloading-backend", "native"]
    spec = s.get("speculative") or {}
    if spec.get("enabled"):
        cmd += [
            "--speculative-config",
            json.dumps({"method": "mtp", "num_speculative_tokens": spec.get("num_tokens", 3)}),
        ]
    return cmd + list((s.get("extra_args") or {}).get("vllm", []))
