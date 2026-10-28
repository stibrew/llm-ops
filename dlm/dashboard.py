# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate dashboards/dlm.json (Grafana). Each query covers both engines via `or`.
python3 -m dlm.dashboard
"""

import json

from . import ROOT

M = '{model=~"$model"}'


def both(sg, vl, fn=lambda x: x):
    return f"{fn(sg)} or {fn(vl)}"


def rate(metric, w="1m"):
    return f"rate({metric}{M}[{w}])"


def hq(q, sg, vl, w="1m"):
    return f"histogram_quantile({q}, sum by (le, model) ({rate(sg + '_bucket', w)} or {rate(vl + '_bucket', w)}))"


def rate5(sg, vl):
    return f"sum by (model) (rate({sg}{M}[5m]) or rate({vl}{M}[5m]))"


def peak5(sg, vl):
    return f"max by (model) (max_over_time({sg}{M}[5m]) or max_over_time({vl}{M}[5m]))"


# Usage scenario, deduced from traffic shape over 5 min windows; first matching rule wins.
PROMPT = rate5("sglang:prompt_tokens_total", "vllm:prompt_tokens_total")
GEN = rate5("sglang:generation_tokens_total", "vllm:generation_tokens_total")
CACHED = rate5("sglang:cached_tokens_total", "vllm:prefix_cache_hits_total")
HIT = f"{CACHED} / {PROMPT}"
UNCACHED = f"({PROMPT} - {CACHED})"  # prompt tokens that actually cost prefill compute
QUEUE = peak5("sglang:num_queue_reqs", "vllm:num_requests_waiting")
KV = peak5("sglang:token_usage", "vllm:kv_cache_usage_perc")
LONG_RATIO, AGENT_HIT, KV_FULL = 10, 0.5, 0.9
SCENARIOS = {0: ("idle", "text"), 1: ("chat", "green"), 2: ("agent / multi-turn", "blue"),
             3: ("long-context", "purple"), 4: ("capacity-bound", "red")}  # fmt: skip
SCENARIO = (
    f"(({PROMPT} + {GEN}) == 0)"
    f" or ((({QUEUE}) > 0 or ({KV}) > {KV_FULL}) * 0 + 4)"
    f" or ((({UNCACHED} / {GEN}) > {LONG_RATIO}) * 0 + 3)"
    f" or ((({HIT}) > {AGENT_HIT}) * 0 + 2)"
    f" or ((({GEN}) > 0) * 0 + 1)"
)

# SLO (configs' slo: block): TTFT <= 2 s and >= 30 tok/s per user. Histogram buckets only allow
# le="2.0" and le="0.03" (= 33 tok/s, slightly stricter than 30).
SLO_TTFT_LE, SLO_TPOT_LE = "2.0", "0.03"


def ok_share(sg, vl, le):
    """Share of requests (5m) whose value fell in the bucket <= le."""
    good = rate5(f'{sg}_bucket{{le="{le}"}}', f'{vl}_bucket{{le="{le}"}}').replace(f"}}{M}", ',model=~"$model"}')
    return f"{good} / {rate5(sg + '_count', vl + '_count')}"


TTFT_OK = ok_share("sglang:time_to_first_token_seconds", "vllm:time_to_first_token_seconds", SLO_TTFT_LE)
TPOT_OK = ok_share(
    "sglang:request_time_per_output_token_seconds", "vllm:request_time_per_output_token_seconds", SLO_TPOT_LE
)
REQS = rate5("sglang:e2e_request_latency_seconds_count", "vllm:e2e_request_latency_seconds_count")
CTX = 'max by (model) (dlm_model_context_length{model=~"$model"})'
PROMPT_HIST = ("sglang:prompt_tokens_histogram", "vllm:request_prompt_tokens")
DEPLOYED_ZERO = f"({CTX} * 0)"  # 0 for every deployed model, so a model without errors (or traffic) still shows


def rejected(c):
    req = "dlm_gateway_requests_total"
    return (
        f'(sum by (model) (rate({req}{{model=~"$model",code=~"{c}.."}}[5m]))'
        f" / sum by (model) (rate({req}{M}[5m]))) or {DEPLOYED_ZERO}"
    )


PANELS = [
    # title, unit, [(legend, expr)]
    (
        "Output tokens/s",
        "short",
        [
            (
                "{{model}}",
                f"sum by (model) ({rate('sglang:generation_tokens_total')} or {rate('vllm:generation_tokens_total')})",
            )
        ],
    ),
    (
        "Prompt tokens/s",
        "short",
        [("{{model}}", f"sum by (model) ({rate('sglang:prompt_tokens_total')} or {rate('vllm:prompt_tokens_total')})")],
    ),
    (
        "TTFT p50 / p95",
        "s",
        [
            ("p50 {{model}}", hq(0.5, "sglang:time_to_first_token_seconds", "vllm:time_to_first_token_seconds")),
            ("p95 {{model}}", hq(0.95, "sglang:time_to_first_token_seconds", "vllm:time_to_first_token_seconds")),
        ],
    ),
    (
        "Per-user decode speed (1 / ITL p50)",
        "short",
        [("{{model}}", "1 / " + hq(0.5, "sglang:inter_token_latency_seconds", "vllm:inter_token_latency_seconds"))],
    ),
    (
        "Inter-token latency p95",
        "s",
        [("{{model}}", hq(0.95, "sglang:inter_token_latency_seconds", "vllm:inter_token_latency_seconds"))],
    ),
    (
        "Running requests",
        "short",
        [("{{model}} r{{replica}}", both(f"sglang:num_running_reqs{M}", f"vllm:num_requests_running{M}"))],
    ),
    (
        "Queued requests",
        "short",
        [("{{model}} r{{replica}}", both(f"sglang:num_queue_reqs{M}", f"vllm:num_requests_waiting{M}"))],
    ),
    (
        "KV cache usage",
        "percentunit",
        [("{{model}} r{{replica}}", both(f"sglang:token_usage{M}", f"vllm:kv_cache_usage_perc{M}"))],
    ),
    (
        "Prefix cache hit rate",
        "percentunit",
        [
            (
                "{{model}}",
                f"sglang:cache_hit_rate{M} or (sum by (model) ({rate('vllm:prefix_cache_hits_total')})"
                f" / sum by (model) ({rate('vllm:prefix_cache_queries_total')}))",
            )
        ],
    ),
    (
        "Speculative accept length",
        "short",
        [
            (
                "{{model}}",
                f"sglang:spec_accept_length{M} or (1 + sum by (model) "
                f"({rate('vllm:spec_decode_num_accepted_tokens_total')})"
                f" / sum by (model) ({rate('vllm:spec_decode_num_drafts_total')}))",
            )
        ],
    ),
    (
        "Prompt : output token ratio (5m)",
        "short",
        [("all {{model}}", f"{PROMPT} / {GEN}"), ("uncached {{model}}", f"{UNCACHED} / {GEN}")],
    ),
    ("Prefix cache hit, token-weighted (5m)", "percentunit", [("{{model}}", HIT)]),
    (
        "Prompt length p50 / p95",
        "short",
        [
            ("p50 {{model}}", hq(0.5, "sglang:prompt_tokens_histogram", "vllm:request_prompt_tokens", "5m")),
            ("p95 {{model}}", hq(0.95, "sglang:prompt_tokens_histogram", "vllm:request_prompt_tokens", "5m")),
        ],
    ),
    (
        "Context fill: prompt length / max context (5m)",
        "percentunit",
        [(f"p{q} {{{{model}}}}", f"{hq(q / 100, *PROMPT_HIST, '5m')} / {CTX}") for q in (50, 99)],
    ),  # fmt: skip
    (
        f"SLO: share of requests with TTFT <= {SLO_TTFT_LE}s / per-token <= {SLO_TPOT_LE}s (5m)",
        "percentunit",
        [("TTFT ok {{model}}", TTFT_OK), ("speed ok {{model}}", TPOT_OK)],
    ),
    (
        "SLO goodput: req/s meeting both (upper bound)",
        "reqps",
        # min(TTFT ok, speed ok) x request rate; `(a <= b) or b` is a per-model min in PromQL
        [("goodput {{model}}", f"(({TTFT_OK}) <= ({TPOT_OK}) or ({TPOT_OK})) * {REQS}"), ("all {{model}}", REQS)],
    ),
    (
        "Replica startup time (launch -> healthy)",
        "s",
        [("{{model}} r{{replica}} job {{job}}", 'dlm_replica_startup_seconds{model=~"$model"}')],
    ),  # fmt: skip
    (
        "Gateway responses by HTTP status (req/s)",
        "reqps",
        [("{{model}} {{code}}", f"sum by (model, code) (rate(dlm_gateway_requests_total{M}[5m]))")],
    ),
    (
        "Rejected requests: 4xx / 5xx share (5m)",
        "percentunit",
        [(f"{{{{model}}}} {c}xx", rejected(c)) for c in (4, 5)],
    ),
    ("GPU utilization", "percent", [("{{node}} gpu{{gpu}} ({{model}})", f"dlm_gpu_utilization_gpu{M}")]),
    ("GPU memory used", "decmbytes", [("{{node}} gpu{{gpu}} ({{model}})", f"dlm_gpu_memory_used{M}")]),
    ("GPU power", "watt", [("{{node}} gpu{{gpu}}", f"dlm_gpu_power_draw{M}")]),
    ("GPU temperature", "celsius", [("{{node}} gpu{{gpu}}", f"dlm_gpu_temperature_gpu{M}")]),
]


def build():
    panels = [
        {
            "type": "stat",
            "title": "Replicas up",
            "gridPos": {"x": 0, "y": 0, "w": 24, "h": 3},
            "datasource": {"type": "prometheus", "uid": "prometheus"},
            "targets": [
                {
                    "refId": "A",
                    "expr": 'sum by (model) (up{job="engines",model=~"$model"})',
                    "legendFormat": "{{model}}",
                }
            ],
            "options": {"textMode": "value_and_name", "colorMode": "background"},
        },
        {
            "type": "state-timeline",
            "title": "Usage scenario (5m window)",
            "description": f"First match wins: idle (no tokens) > capacity-bound (queue > 0 or KV > {KV_FULL:.0%}) > "
            f"long-context (uncached prompt:output > {LONG_RATIO}) > agent (prefix hit > {AGENT_HIT:.0%}) > chat.",
            "gridPos": {"x": 0, "y": 3, "w": 24, "h": 6},
            "datasource": {"type": "prometheus", "uid": "prometheus"},
            "targets": [{"refId": "A", "expr": SCENARIO, "legendFormat": "{{model}}"}],
            "fieldConfig": {
                "defaults": {
                    "mappings": [
                        {
                            "type": "value",
                            "options": {
                                str(k): {"text": name, "color": color, "index": k}
                                for k, (name, color) in SCENARIOS.items()
                            },
                        }
                    ],
                    "color": {"mode": "thresholds"},
                },
                "overrides": [],
            },
            "options": {"showValue": "auto", "mergeValues": True, "legend": {"showLegend": False}},
        },
    ]
    for i, (title, unit, queries) in enumerate(PANELS):
        panels.append(
            {
                "type": "timeseries",
                "title": title,
                "gridPos": {"x": (i % 2) * 12, "y": 9 + (i // 2) * 8, "w": 12, "h": 8},
                "datasource": {"type": "prometheus", "uid": "prometheus"},
                "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
                "targets": [
                    {"refId": chr(65 + j), "expr": e, "legendFormat": leg} for j, (leg, e) in enumerate(queries)
                ],
            }
        )
    return {
        "uid": "dlm",
        "title": "dlm - LLM serving",
        "schemaVersion": 39,
        "refresh": "10s",
        "time": {"from": "now-1h", "to": "now"},
        "templating": {
            "list": [
                {
                    "name": "model",
                    "type": "query",
                    "datasource": {"type": "prometheus", "uid": "prometheus"},
                    "query": 'label_values(up{job="engines"}, model)',
                    "includeAll": True,
                    "multi": True,
                    "current": {"text": "All", "value": "$__all"},
                    "refresh": 2,
                }
            ]
        },
        "panels": panels,
    }


if __name__ == "__main__":
    out = ROOT / "dashboards" / "dlm.json"
    out.write_text(json.dumps(build(), indent=1))
    print(f"wrote {out}")
