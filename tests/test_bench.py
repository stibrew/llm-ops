# SPDX-License-Identifier: GPL-3.0-or-later
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from dlm import evals, sweep


def bench_cfg(engine):
    return {
        "engine": engine,
        "served_name": "m",
        "_snapshot": "/snap",
        "serving": {"extra_args": {"vllm": ["--trust-remote-code"]}},
        "bench": {"concurrency": [1, 3, 8], "input_len": 2048, "output_len": 512, "prompts_per_level": 8},
    }


def test_bench_cmd(tmp_path):
    out = tmp_path / "perf.jsonl"
    s = sweep.bench_cmd(bench_cfg("sglang"), 31000, 3, 32, out)
    assert s[:3] == ["python3", "-m", "sglang.bench_serving"] and s[-2:] == ["--output-file", str(out)]
    v = sweep.bench_cmd(bench_cfg("vllm"), 31000, 3, 32, out)
    assert v[:3] == ["vllm", "bench", "serve"]
    for flag, val in [("--max-concurrency", "3"), ("--num-prompts", "32"), ("--model", "m"), ("--tokenizer", "/snap"),
                      ("--metric-percentiles", "50,95,99"), ("--result-dir", str(tmp_path)),
                      ("--result-filename", "perf.jsonl"), ("--base-url", "http://127.0.0.1:31000")]:  # fmt: skip
        assert v[v.index(flag) + 1] == val
    assert {"--ignore-eos", "--save-result", "--append-result", "--trust-remote-code"} <= set(v)


def test_run_perf_vllm_uses_vllm_image(tmp_path, monkeypatch):
    """vllm bench serve --append-result: no trailing newline; a failed level must not reuse the previous row."""
    images = {"vllm": tmp_path / "vllm.sif", "sglang": tmp_path / "sglang.sif"}
    monkeypatch.setattr(sweep, "IMAGES", images)
    monkeypatch.setenv("DLM_ENV", "A=1")
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd[1])
        c = int(cmd[cmd.index("--max-concurrency") + 1])
        out = tmp_path / "perf.jsonl"
        if c != 3:  # c=3 fails
            row = {"output_throughput": 100.0 * c, "total_token_throughput": 500.0, "p95_ttft_ms": 900,
                   "median_ttft_ms": 400, "median_tpot_ms": 25, "completed": 32,
                   "spec_decode_acceptance_length": 2.5}  # fmt: skip
            with open(out, "a") as f:
                f.write(("\n" if out.exists() and out.stat().st_size else "") + json.dumps(row))
        return type("R", (), {"stdout": "", "stderr": ""})()

    monkeypatch.setattr(sweep.subprocess, "run", fake_run)
    levels = sweep.run_perf(bench_cfg("vllm"), 31000, tmp_path)
    assert seen == [str(images["vllm"])] * 3
    assert levels[1] == {"concurrency": 3, "error": "benchmark produced no result"}
    lv = levels[2]
    assert lv["output_tok_s"] == 800 and lv["total_tok_s"] == 500 and lv["ttft_p95_s"] == 0.9
    assert lv["user_tok_s"] == 40 and lv["accept_length"] == 2.5


def test_perf_level_sglang_keys():
    lv = sweep.perf_level(1, {"output_throughput": 10, "total_throughput": 20, "p99_ttft_ms": 3000, "accept_length": 3})
    assert lv["total_tok_s"] == 20 and lv["ttft_p95_s"] == 3.0 and lv["accept_length"] == 3 and lv["user_tok_s"] is None


def test_request_options():
    opts = evals.request_options(["--chat-template-kwargs", '{"enable_thinking": false}', "--max-tokens", 1024])
    assert opts == {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 1024}
    with pytest.raises(ValueError):
        evals.request_options(["--top-k", "1"])


@pytest.mark.parametrize(
    "text,want",
    [
        ("so 3+4=7\nAnswer: 1,234", 1234),
        ("Answer: $18.", 18),
        ("it is 5 then 72", 72),
        ("Answer: x\n 6", 6),
        ("", None),
    ],
)
def test_extract(text, want):
    assert evals.extract(text) == want


@pytest.fixture
def endpoint():
    bodies = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            q = body["messages"][0]["content"]
            text = "Answer: 4" if "2+2" in q else "I think 10"
            out = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", bodies
    srv.shutdown()


def test_gsm8k(tmp_path, endpoint):
    url, bodies = endpoint
    data = tmp_path / "gsm8k.jsonl"
    rows = [{"question": "2+2?", "answer": "2+2=4\n#### 4"}, {"question": "5+6?", "answer": "#### 11"}] * 2
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    extra = ["--chat-template-kwargs", '{"enable_thinking": false}', "--max-tokens", "1024"]
    score = evals.gsm8k(url, "m", num_examples=3, threads=2, extra_args=extra, log=tmp_path / "log.jsonl", data=data)
    assert score == pytest.approx(2 / 3)
    assert len(bodies) == 3
    assert all(b["temperature"] == 0 and b["max_tokens"] == 1024 and b["model"] == "m" for b in bodies)
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 3


def test_gsm8k_unreachable_is_no_score(tmp_path):
    data = tmp_path / "gsm8k.jsonl"
    data.write_text(json.dumps({"question": "q", "answer": "#### 1"}) + "\n")
    assert evals.gsm8k("http://127.0.0.1:9", "m", data=data) is None


def test_run_quality_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(evals, "GSM8K", tmp_path / "missing.jsonl")
    cfg = {"served_name": "m", "bench": {"quality": {"evals": ["gsm8k", "mmlu"]}}}
    assert sweep.run_quality(cfg, 9, tmp_path) == {"gsm8k": None, "mmlu": None}
