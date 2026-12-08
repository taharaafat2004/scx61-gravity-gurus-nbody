#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHONPATH="${REPO_ROOT}" python3 -m src.common.ic \
    --n 240 \
    --seed 42 \
    --out data/sample/sample_n240_seed42.npz
