#!/bin/sh
# The probe table (tab:probe), synthetic half: 5 seeds x 3 mechanisms x 4 ring sets = 60 views, three rounds after
# entry, one process. No private data. Writes plugin/out/probe_playground.json and plugin/out/snippet_probe.tex (the
# forest rows appear only if plugin/out/probe_forest.json exists, from
# python -I plugin/probe_table.py forest --data-dir D).
# Usage: sh scripts/probe_synthetic.sh                (interpreter: $PYTHON, default python)
#        sh scripts/probe_synthetic.sh --out DIR      arguments are passed on (--seeds, --rounds, --out)
set -e
PY="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
cd "$ROOT" && "$PY" -I plugin/probe_table.py playground "$@"
