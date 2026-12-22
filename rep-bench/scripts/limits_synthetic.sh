#!/bin/sh
# The named limits of the plug-in interface (tab:limits) on the synthetic graph: the ten rules of plugin/limits.py
# (rule 3 in three forms, rule 8 in two) against the 16 ring variants of the audit, 2 seeds, one process, plus the two
# plain mechanisms they are added to, and rules 1 and 2 against an emulation of the package before A16.
# No private data. Every number it prints is SYNTHETIC.
# Usage: sh scripts/limits_synthetic.sh              (interpreter: $PYTHON, default python; seeds: $LIMITS_SEEDS, default 2)
#        sh scripts/limits_synthetic.sh --out F.json  arguments are passed on (--rules, --out)
set -e
PY="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
cd "$ROOT" && "$PY" -I plugin/limits.py --seeds "${LIMITS_SEEDS:-2}" --before "$@"
