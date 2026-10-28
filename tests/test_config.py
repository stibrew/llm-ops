# SPDX-License-Identifier: GPL-3.0-or-later
from dlm.config import sweep_variants, validate


def test_shipped_configs_valid(store, cfg):
    for name in (
        "glm-4.7-a100",
        "qwen3.8-flash-next-a100",
        "qwen3.8-27b-b300",
        "deepseek-v4.1-flash-b300",
        "kimi-k3-b300",
    ):
        assert validate(cfg(name)) == [], name


def test_missing_image(store, cfg):
    (store / "images" / "vllm.sif").unlink()
    assert any("image not imported" in e for e in validate(cfg("glm-4.7-a100")))


def test_bad_engine(store, cfg):
    c = cfg("glm-4.7-a100")
    c["engine"] = "tgi"
    assert any("engine must be" in e for e in validate(c))


def test_too_many_gpus(store, cfg):
    c = cfg("qwen3.8-27b-b300")
    c["serving"]["replicas"] = 2
    assert validate(c) == ["tp*pp*replicas = 4 > slurm.gpus*nodes = 2"]


def test_multi_node_rules(store, cfg):
    c = cfg("glm-4.7-a100")
    c["engine"] = "sglang"
    assert any("only implemented for vllm" in e for e in validate(c))
    c = cfg("glm-4.7-a100")
    c["serving"]["tp"], c["serving"]["pp"], c["slurm"]["nodes"] = 3, 1, 2
    assert any("does not split evenly" in e for e in validate(c))


def test_dspark_needs_sglang(store, cfg):
    c = cfg("qwen3.8-flash-next-a100")
    c["serving"]["speculative"] = {"enabled": True, "method": "dspark"}
    assert any("only supported by sglang" in e for e in validate(c))


def test_sweep_variants(store, cfg):
    vs = sweep_variants(cfg("qwen3.8-27b-b300"))
    assert len(vs) == 8
    assert all(v["errors"] == [] for v in vs)
    v = next(v for v in vs if v["id"] == "engine=sglang_tp=1_spec=off_kv=fp8")
    assert v["config"]["serving"]["tp"] == 1 and v["config"]["serving"]["kv_cache_dtype"] == "fp8"
    assert "sweep" not in v["config"]


def test_idle_gpus_rejected_for_deployments_only(store, cfg):
    c = cfg("qwen3.8-27b-b300")
    c["serving"]["tp"] = 1
    assert validate(c) == ["tp*pp*replicas = 1 < slurm.gpus*nodes = 2"]
    assert validate(c, sweep=True) == []
    c = cfg("glm-4.7-a100")
    c["serving"]["pp"] = 1
    assert any("4 < slurm.gpus*nodes = 8" in e for e in validate(c))


def test_served_name_charset(store, cfg):
    for bad in ("a b", "x;y", "m/1", "q{1}", ""):
        c = cfg("glm-4.7-a100")
        c["served_name"] = bad
        assert any("served_name must match" in e for e in validate(c)), bad
    c = cfg("glm-4.7-a100")
    c["served_name"] = "GLM-4.7_fp8.v2"
    assert validate(c) == []
