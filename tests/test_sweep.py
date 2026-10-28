# SPDX-License-Identifier: GPL-3.0-or-later
import json

from dlm.sweep import score_run

SLO = {"min_user_tok_s": 20, "ttft_p95_s": 2.0, "min_users": 3}


def result(tmp_path, vid, quality, tok_s=1000, user_tok_s=30, ttft=1.0, kv="auto", spec=False):
    cfg = {
        "engine": "vllm",
        "serving": {"kv_cache_dtype": kv, "speculative": {"enabled": spec}},
        "slo": SLO,
        "bench": {"quality": {"max_drop_pct": 1.0}},
    }
    lv = {"concurrency": 3, "output_tok_s": tok_s, "user_tok_s": user_tok_s, "ttft_p95_s": ttft}
    d = tmp_path / vid
    d.mkdir()
    r = {"id": vid, "config": cfg, "status": "ok", "perf": [lv], "quality": quality}
    (d / "result.json").write_text(json.dumps(r))


def test_lossy_within_gate_wins(tmp_path):
    result(tmp_path, "ref", {"gsm8k": 0.90}, tok_s=1000)
    result(tmp_path, "fp8", {"gsm8k": 0.895}, tok_s=1500, kv="fp8")
    w = score_run(tmp_path)
    assert w["id"] == "fp8"
    assert json.loads((tmp_path / "best.json").read_text())["serving"]["kv_cache_dtype"] == "fp8"


def test_lossy_over_gate_fails(tmp_path):
    result(tmp_path, "ref", {"gsm8k": 0.90}, tok_s=1000)
    result(tmp_path, "fp8", {"gsm8k": 0.80}, tok_s=1500, kv="fp8")
    assert score_run(tmp_path)["id"] == "ref"


def test_slo_miss(tmp_path):
    result(tmp_path, "ref", {"gsm8k": 0.9}, ttft=5.0)
    assert score_run(tmp_path) is None
    assert "No variant met" in (tmp_path / "summary.md").read_text()


def test_lossy_without_eval_fails(tmp_path):
    result(tmp_path, "ref", {}, tok_s=1000)
    result(tmp_path, "spec", {}, tok_s=1500, spec=True)
    assert score_run(tmp_path)["id"] == "ref"


def test_lossy_without_reference_fails(tmp_path):
    result(tmp_path, "ref", {"gsm8k": None}, tok_s=1000)  # reference eval failed
    result(tmp_path, "fp8", {"gsm8k": 0.9}, tok_s=1500, kv="fp8")
    assert score_run(tmp_path)["id"] == "ref"
