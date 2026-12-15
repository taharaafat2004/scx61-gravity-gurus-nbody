#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

python3 -c "import socket; socket.create_connection(('node0', 6379), timeout=1).close()" 2>/dev/null \
    || bash src/distributed/ray_up.sh

PYTHONPATH="${REPO_ROOT}" python3 -m benchmarks.run_benchmarks "$@"
PYTHONPATH="${REPO_ROOT}" python3 -m benchmarks.plot_results
python3 web/export_data.py
