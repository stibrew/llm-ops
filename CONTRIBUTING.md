# Contributing

## Set up

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
git config core.hooksPath .githooks        # run lint and license checks on every commit
```

## Check

```bash
.githooks/pre-commit                       # ruff, ruff format, yamllint, shellcheck, SPDX headers
.venv/bin/pytest tests                     # no GPU, network or weights needed
```

CI (`.github/workflows/`) runs the same checks, plus a CPU smoke deploy through the gateway.

## Conventions

- **Commits:** one line, imperative, no body (e.g. `Raise Kimi K2.7 prefill chunk to 32K`).
- **License header:** every new source file starts with `# SPDX-License-Identifier: GPL-3.0-or-later`
  (after the shebang; `//` in JavaScript).
- **Models:** only from the publisher's own Hugging Face organisation, pinned to a `revision:` SHA.
- **Config names:** `configs/<model>-<gpu>.yaml`, `stacks/<gpu>-<site>.yaml`.
- **Keep it lean:** only what is needed to run, monitor or tune LLMs. Never commit `state/`, `store/` or
  secrets (`state/gateway/api_key`, `grafana_admin_password`).

By contributing you agree that your work is licensed under GPL-3.0-or-later.
