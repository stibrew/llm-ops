# SPDX-License-Identifier: GPL-3.0-or-later
"""Load, override and validate deployment configs."""

import copy
import itertools
import re

import yaml

from . import HF_HOME, IMAGES, ROOT


def load_yaml(path):
    with open(ROOT / path if not str(path).startswith("/") else path) as f:
        return yaml.safe_load(f)


def set_dotted(cfg, key, value):
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = value


def get_dotted(cfg, key, default=None):
    node = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def snapshot_path(cfg):
    """Local path of the pinned HF snapshot (weights are pre-downloaded; jobs run offline)."""
    repo = "models--" + cfg["model"].replace("/", "--")
    return HF_HOME / "hub" / repo / "snapshots" / cfg["revision"]


def validate(cfg, sweep=False):
    """Errors in cfg. A sweep variant may use fewer GPUs than the job (one allocation fits the largest variant);
    a deployment must use exactly the GPUs it requests."""
    s = cfg["serving"]
    errors = []
    if not re.fullmatch(r"[A-Za-z0-9._-]+", str(cfg.get("served_name", ""))):
        errors.append(
            f"served_name must match [A-Za-z0-9._-]+ (it is an nginx location), got {cfg.get('served_name')!r}"
        )
    if cfg["engine"] not in ("sglang", "vllm"):
        errors.append(f"engine must be sglang or vllm, got {cfg['engine']}")
    elif not IMAGES[cfg["engine"]].exists():
        errors.append(f"image not imported: {IMAGES[cfg['engine']]}")
    nodes = cfg["slurm"].get("nodes", 1)
    used, have = s["tp"] * s.get("pp", 1) * s.get("replicas", 1), cfg["slurm"]["gpus"] * nodes
    if used > have or (used < have and not sweep):
        errors.append(f"tp*pp*replicas = {used} {'>' if used > have else '<'} slurm.gpus*nodes = {have}")
    if nodes > 1:
        if cfg["engine"] != "vllm":
            errors.append("multi-node (slurm.nodes > 1) is only implemented for vllm")
        if s.get("replicas", 1) != 1:
            errors.append("multi-node deployments run one replica")
        if (s["tp"] * s.get("pp", 1)) % nodes:
            errors.append(f"tp*pp = {s['tp'] * s.get('pp', 1)} does not split evenly over {nodes} nodes")
    method = s.get("speculative", {}).get("method")
    if s.get("speculative", {}).get("enabled") and method in ("dspark", "dflash") and cfg["engine"] != "sglang":
        errors.append(f"speculative.method {method} is only supported by sglang")
    return errors


def sweep_variants(cfg):
    """Cartesian product of cfg['sweep'] applied on top of cfg. Invalid combos are kept with their errors."""
    grid = cfg.get("sweep") or {}
    keys = list(grid)
    variants = []
    for values in itertools.product(*(grid[k] for k in keys)):
        v = copy.deepcopy(cfg)
        v.pop("sweep", None)
        for k, val in zip(keys, values, strict=True):
            set_dotted(v, k, val)
        # A sweep runs one replica on the job's GPUs; replicas only change at deploy time.
        v["serving"]["replicas"] = 1
        if "serving.tp" in grid and v["serving"].get("ep"):
            v["serving"]["ep"] = v["serving"]["tp"]
        tag = "_".join(f"{_label(k)}={_short(val)}" for k, val in zip(keys, values, strict=True))
        variants.append({"id": tag or "base", "config": v, "errors": validate(v, sweep=True)})
    return variants


LABELS = {
    "serving.speculative.enabled": "spec",
    "serving.kv_cache_dtype": "kv",
    "serving.cpu_kv_offload": "offload",
    "serving.chunked_prefill_tokens": "chunk",
}


def _label(key):
    return LABELS.get(key, key.split(".")[-1])


def _short(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    return v
