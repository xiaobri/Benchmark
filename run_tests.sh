#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/tools${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" tools/transfer.py
"$PYTHON_BIN" tools/tuning.py
"$PYTHON_BIN" tools/analyze.py
"$PYTHON_BIN" tools/gaps.py
"$PYTHON_BIN" tools/refits.py
"$PYTHON_BIN" tools/precision_audit.py
"$PYTHON_BIN" tools/direct_report.py
"$PYTHON_BIN" -m unittest discover -s tests -p 'test_*.py' -v
