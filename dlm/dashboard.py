"""Generate dashboards/dlm.json (Grafana). Each query covers both engines via `or`.
python3 -m dlm.dashboard
"""

import json

from . import ROOT

M = '{model=~"$model"}'


def both(sg, vl, fn=lambda x: x):
    return f"{fn(sg)} or {fn(vl)}"


def rate(metric):
    return f"rate({metric}{M}[1m])"


def hq(q, sg, vl):
    return f"histogram_quantile({q}, sum by (le, model) ({rate(sg + '_bucket')} or {rate(vl + '_bucket')}))"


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
        }
    ]
    for i, (title, unit, queries) in enumerate(PANELS):
        panels.append(
            {
                "type": "timeseries",
                "title": title,
                "gridPos": {"x": (i % 2) * 12, "y": 3 + (i // 2) * 8, "w": 12, "h": 8},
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
