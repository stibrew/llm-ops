# SPDX-License-Identifier: GPL-3.0-or-later
"""GSM8K against any OpenAI-compatible endpoint (stdlib only), so the quality gate is engine-independent.

Zero-shot chat, greedy; the score is the fraction of exact numeric answers. Both engines see identical requests,
so variants are compared like for like. Dataset: $DLM_STORE/datasets/gsm8k_test.jsonl (README).
"""

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import STORE

GSM8K = STORE / "datasets" / "gsm8k_test.jsonl"
PROMPT = "{q}\nSolve this step by step, then give the final answer on its own last line as 'Answer: <number>'."
NUMBER = re.compile(r"-?[\d,]*\.?\d+")


def request_options(extra_args):
    """bench.quality.extra_args (CLI-style list) -> request body fields."""
    opts, args = {}, [str(a) for a in extra_args]
    for flag, val in zip(args[::2], args[1::2], strict=True):
        if flag == "--max-tokens":
            opts["max_tokens"] = int(val)
        elif flag == "--chat-template-kwargs":
            opts["chat_template_kwargs"] = json.loads(val)
        else:
            raise ValueError(f"unsupported quality extra_arg {flag}")
    return opts


def extract(text):
    """Number after the last 'Answer:', else the last number in the text."""
    if "Answer:" in text and (nums := NUMBER.findall(text.rsplit("Answer:", 1)[1])):
        return _num(nums[0])
    nums = NUMBER.findall(text)
    return _num(nums[-1]) if nums else None


def _num(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def ask(base_url, model, question, opts, timeout=600):
    body = {"model": model, "messages": [{"role": "user", "content": PROMPT.format(q=question)}], "temperature": 0}
    body.update(opts)
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        msg = json.load(r)["choices"][0]["message"]
    return msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""


def gsm8k(base_url, model, num_examples=200, threads=32, extra_args=(), log=None, data=None):
    """Accuracy on the first num_examples test problems; per-example records go to `log` (jsonl) if given."""
    with open(data or GSM8K) as f:
        rows = [json.loads(line) for line in f if line.strip()][:num_examples]
    opts = request_options(extra_args)

    def one(row):
        gold = _num(row["answer"].rsplit("####", 1)[1].strip())
        try:
            out, err = ask(base_url, model, row["question"], opts), None
        except Exception as e:  # a failed request counts as wrong, and is logged
            out, err = "", repr(e)
        pred = extract(out)
        return {"gold": gold, "pred": pred, "correct": pred is not None and pred == gold, "error": err, "output": out}

    with ThreadPoolExecutor(threads) as pool:
        recs = list(pool.map(one, rows))
    if log:
        with open(log, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
    if not recs or all(r["error"] for r in recs):
        return None  # the endpoint never answered: no score, not a zero
    return sum(r["correct"] for r in recs) / len(recs)


EVALS = {"gsm8k": gsm8k}
