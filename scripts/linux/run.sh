#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${NEIN_PYTHON:-python}" -u -B "$root/run.py" "$@"
