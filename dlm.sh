#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Convenience wrapper: ./dlm.sh <command> ...
cd "$(dirname "$0")" || exit 1
# shellcheck source=/dev/null
[ -f site.env ] && source site.env      # same site profile the jobs use (scripts/job-env.sh)
exec .venv/bin/python -m dlm "$@"
