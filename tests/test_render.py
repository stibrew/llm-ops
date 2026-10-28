import json

from dlm import render
from dlm.render import render_stack, render_sweep, stack_slurm


def headers(path):
    return [line for line in path.read_text().splitlines() if line.startswith("#SBATCH")]


def test_leonardo(store):
    files, gpus, warnings = render_stack("stacks/leonardo.yaml")
    assert gpus == 12
    assert len(warnings) == 2  # no weights in tmp_path
    gw, qwen, glm = files
    h = headers(glm)
    for line in (
        "#SBATCH --partition=boost_usr_prod",
        "#SBATCH --account=euhpc_d30_031",
        "#SBATCH --qos=qos_lowprio",
        "#SBATCH --time=12:00:00",
        "#SBATCH --time-min=02:00:00",
        "#SBATCH --nodes=2",
        "#SBATCH --gres=gpu:4",
    ):
        assert line in h
    assert not any("--nodelist" in line for line in h)
    body = glm.read_text()
    assert "exec srun --ntasks-per-node=1 --cpus-per-task=32 --gres=gpu:4 --kill-on-bad-exit=1" in body
    assert "DLM_MASTER_ADDR=" in body
    assert "Wall time is yours" not in body
    assert "exec srun" not in qwen.read_text()
    assert "#SBATCH --nodes=1" in headers(qwen)
    # gateway: no slurm block of its own, so it inherits the stack's and outlives no model
    gh = headers(gw)
    assert "#SBATCH --partition=boost_usr_prod" in gh and "#SBATCH --time=12:00:00" in gh
    assert "#SBATCH --cpus-per-task=4" in gh and "#SBATCH --mem=12G" in gh
    assert not any("--gres" in line for line in gh)
    spec = json.loads((render.JOBS / "glm-4.7.json").read_text())
    assert spec["nnodes"] == 2 and spec["pp"] == 2 and spec["base_port"] == 31000
    assert json.loads((render.JOBS / "qwen3.8-flash-next.json").read_text())["base_port"] == 30000
    assert (render.GATEWAY / "api_key").stat().st_mode & 0o777 == 0o600


def test_b300_legacy(store):
    files, gpus, _ = render_stack("stacks/b300-pair.yaml")
    assert gpus == 8
    gw, ds, kimi = files
    assert "#SBATCH --partition=hackathon" in headers(ds)
    assert "#SBATCH --nodelist=dgx11" in headers(ds)
    assert not any("--nodelist" in line for line in headers(kimi))  # node: null -> any free node
    assert "#SBATCH --nodelist=dgx11" in headers(gw)
    assert not any("--time" in line for line in headers(ds))
    assert "Wall time is yours" in ds.read_text()


def test_stack_slurm():
    assert stack_slurm({"partition": "p"}) == {"partition": "p"}
    assert stack_slurm({"slurm": {"partition": "q", "qos": "x"}, "partition": "p"})["partition"] == "q"


def test_sweep(store):
    f, variants, warn = render_sweep("configs/qwen3.8-27b.yaml", {"partition": "p", "time": "01:00:00"})
    assert len(variants) == 8 and warn
    assert "#SBATCH --gres=gpu:2" in headers(f) and "#SBATCH --time=01:00:00" in headers(f)
    plan = json.loads((f.parent / "plan.json").read_text())
    assert all(v["spec"]["register"] is False for v in plan["variants"])


def test_reservation(store):
    h = render._sbatch_header("x", {"partition": "p", "qos": "qos_lowprio", "reservation": "s_tra_ncc2"}, None)
    assert "#SBATCH --reservation=s_tra_ncc2" in h and "#SBATCH --qos=qos_lowprio" in h
    assert "--reservation" not in render._sbatch_header("x", {"partition": "p"}, None)


def test_time_min(store):
    h = render._sbatch_header("x", {"partition": "p", "time": "12:00:00", "time_min": "02:00:00"}, None)
    assert "#SBATCH --time=12:00:00" in h and "#SBATCH --time-min=02:00:00" in h


def test_alerts_per_model_slo(store):
    import yaml

    render_stack("stacks/leonardo.yaml")
    prom = yaml.safe_load((render.GATEWAY / "prometheus.yml").read_text())
    assert prom["rule_files"] == [str(render.GATEWAY / "alerts.yml")]
    rules = yaml.safe_load((render.GATEWAY / "alerts.yml").read_text())["groups"][0]["rules"]
    ttft = {r["labels"]["model"]: r["expr"] for r in rules if r["alert"] == "TTFTp95High"}
    assert set(ttft) == {"glm-4.7", "qwen3.8-flash-next"}
    assert ttft["glm-4.7"].count("> 3.0") == 2 and 'model="glm-4.7"' in ttft["glm-4.7"]
    assert ttft["qwen3.8-flash-next"].count("> 2.0") == 2
    assert {"ModelDown", "GPUHot", "KVCacheNearlyFull", "RequestsQueueing"} <= {r["alert"] for r in rules}
