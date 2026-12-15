#!/usr/bin/env bash
set -euo pipefail
umask 077

WORK="${WORK:?Set WORK to the Kural and CHB-MIT work directory}"
FULL="${FULL:?Set FULL to the all-participant vEpiSet work directory}"
DEST="${DEST:?Set DEST to a separate local directory for summaries}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

if [[ "$FULL" -ef "$WORK" || ! -d "$WORK/chb" || ! -d "$WORK/kural" || ! -d "$FULL/vepi" ]]; then
    echo "Prepare Kural, CHB-MIT and the full vEpiSet cohort in separate work roots." >&2
    exit 1
fi
if [[ "${RUN_SCREENED:-0}" == 1 ]]; then
    EXTRA=(--screened)
    STATS=()
    RANKS=()
else
    EXTRA=()
    STATS=(--cohorts kural chb vepi84)
    RANKS=(--public-only)
fi

"$PYTHON_BIN" "$ROOT/tools/public_sweep.py" "$WORK" "$FULL" "${EXTRA[@]}"
"$PYTHON_BIN" "$ROOT/tools/direct_stats.py" "$WORK" "$DEST" --full "$FULL" "${STATS[@]}"
"$PYTHON_BIN" "$ROOT/tools/direct_ranks.py" "$WORK" "$FULL" "$DEST/ranks.csv" "${RANKS[@]}"
"$PYTHON_BIN" "$ROOT/tools/direct_components.py" "$WORK" "$DEST"
