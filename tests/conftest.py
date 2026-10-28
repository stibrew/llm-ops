# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from dlm import config, render, sweep
from dlm.config import load_yaml


@pytest.fixture
def store(tmp_path, monkeypatch):
    """Images exist, weights don't, and everything rendered goes to tmp_path/state."""
    images = {}
    for name in ("sglang", "vllm", "nginx", "prometheus", "grafana"):
        images[name] = tmp_path / "images" / f"{name}.sif"
        images[name].parent.mkdir(exist_ok=True)
        images[name].touch()
    state = tmp_path / "state"
    for mod in (config, render, sweep):
        monkeypatch.setattr(mod, "IMAGES", images, raising=False)
    monkeypatch.setattr(config, "HF_HOME", tmp_path / "hf")
    monkeypatch.setattr(render, "STATE", state)
    monkeypatch.setattr(render, "JOBS", state / "jobs")
    monkeypatch.setattr(render, "GATEWAY", state / "gateway")
    return tmp_path


@pytest.fixture
def cfg():
    """Load a real config by name."""
    return lambda name: load_yaml(f"configs/{name}.yaml")
