#!/bin/sh
# Quick end-to-end check on the synthetic world. No private data. About 2 minutes, 2 processes.
# Usage: sh scripts/quick_synthetic.sh        (interpreter: $PYTHON, default python)
set -e
PY="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg NPROC="${NPROC:-2}"
echo "[1/6] B2 attack profit, 2 seeds";      cd "$ROOT/attack_profit" && A2_SEEDS=2 "$PY" -I sim_profit.py playground && "$PY" -I analyze_profit.py
echo "[2/6] B3 lock-in, 2 seeds, 50 rounds"; cd "$ROOT/lockin" && LOCK_PARTS=A LOCK_SEEDS=2 LOCK_HORIZON=50 "$PY" -I lockin.py playground && LOCK_PARTS=A LOCK_SEEDS=2 LOCK_HORIZON=50 "$PY" -I analyze_lockin.py
echo "[3/6] cohort-only feedback";           cd "$ROOT/bandits" && COHORT_SEEDS=3 "$PY" -I exp4_op3_cohort_sim.py
echo "[4/6] regret against reconstruction";  cd "$ROOT/cohort_feedback" && COHORT_SEEDS=3 "$PY" -I part3c_tradeoff.py 30 quick
echo "[5/6] k-distinct release rule";        cd "$ROOT/kdistinct" && "$PY" -I kdistinct.py 30 quick
echo "[6/6] add-a-mechanism example";        cd "$ROOT" && EX_SEEDS=1 EX_HORIZON=20 "$PY" -I examples/add_mechanism.py
echo "quick_synthetic: all steps finished"
