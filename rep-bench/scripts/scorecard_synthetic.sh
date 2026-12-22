#!/bin/sh
# Public scorecard on the synthetic graph: every registered mechanism, the black-box attacker, B1, B2, B3.
# No private data. Every number it writes is SYNTHETIC.
# Usage: sh scripts/scorecard_synthetic.sh        (interpreter: $PYTHON, default python; processes: $NPROC, default 2)
#        SC_SEEDS=3 SC_HORIZON=50 sh scripts/scorecard_synthetic.sh      a short run
# Output: plugin/out/scorecard_playground.csv, results_scorecard_playground.json, snippet_scorecard_public.tex,
#         scorecard_playground.md, and one file per mechanism, part and seed (reused when the script is run again).
set -e
PY="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export NPROC="${NPROC:-2}"
cd "$ROOT" && "$PY" -I plugin/scorecard_public.py playground "$@"
