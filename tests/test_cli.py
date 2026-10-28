# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from dlm import __main__ as cli
from dlm import render


def test_unknown_command(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["dlm", "deploy"])
    with pytest.raises(SystemExit) as e:
        cli.main()
    assert e.value.code != 0 and "unknown command 'deploy'" in str(e.value.code) and "dlm render" in str(e.value.code)


def test_render_submit_lines(store, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ROOT", store)
    monkeypatch.setattr(cli, "GATEWAY", render.GATEWAY)
    cli.cmd_render("stacks/a100-leonardo.yaml")
    out = capsys.readouterr().out
    assert "  sbatch state/jobs/glm-4.7-a100.sbatch" in out and "<walltime>" not in out
    cli.cmd_render("stacks/b300-dgx.yaml")
    assert "  sbatch --time=<walltime> state/jobs/gateway.sbatch" in capsys.readouterr().out
