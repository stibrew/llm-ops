# SPDX-License-Identifier: GPL-3.0-or-later
from dlm.engine import build_cmd


def opt(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def test_vllm_multi_node_pp(store, cfg):
    cmd = build_cmd(cfg("glm-4.7-a100"))
    assert cmd[:2] == ["vllm", "serve"]
    assert cmd[2].endswith("models--zai-org--GLM-4.7-FP8/snapshots/7b3b5f81eee81be12a6f8da2710eac4bafb0166a")
    assert opt(cmd, "--port") == "{PORT}"
    assert opt(cmd, "--tensor-parallel-size") == "4"
    assert opt(cmd, "--pipeline-parallel-size") == "2"
    assert opt(cmd, "--nnodes") == "2"
    assert opt(cmd, "--node-rank") == "{NODE_RANK}"
    assert opt(cmd, "--master-addr") == "{MASTER_ADDR}"
    assert opt(cmd, "--safetensors-load-strategy") == "eager"
    assert cmd[-5:] == ["--reasoning-parser", "glm45", "--enable-auto-tool-choice", "--tool-call-parser", "glm47"]


def test_vllm_single_node_ep(store, cfg):
    cmd = build_cmd(cfg("qwen3.8-flash-next-a100"))
    assert "--enable-expert-parallel" in cmd
    assert "--nnodes" not in cmd and "--pipeline-parallel-size" not in cmd


def test_vllm_no_load_strategy(store, cfg):
    c = cfg("qwen3.8-flash-next-a100")
    c["serving"].pop("load_strategy", None)
    assert "--safetensors-load-strategy" not in build_cmd(c)


def test_sglang(store, cfg):
    cmd = build_cmd(cfg("deepseek-v4.1-flash-b300"))
    assert cmd[:3] == ["python3", "-m", "sglang.launch_server"]
    assert opt(cmd, "--tp") == "4" and opt(cmd, "--ep-size") == "4"
    assert opt(cmd, "--served-model-name") == "deepseek-v4.1-flash"
