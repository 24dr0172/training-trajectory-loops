#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
../.venv/bin/python -B -u preflight.py 2>&1 | tee -a preflight.log
