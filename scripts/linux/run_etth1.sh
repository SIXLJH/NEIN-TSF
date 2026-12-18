#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$here/run.sh" train ETTh1 --lookback 720 --horizons 96 --seeds 42 2025 2026 "$@"
