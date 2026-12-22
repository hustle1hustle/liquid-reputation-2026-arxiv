#!/bin/zsh
# B3 prior sensitivity and spectral width sweep. NPROC=2 unless set. Interpreter: $PYTHON, default python.
# Uses the environment options of core/q3_strict.py (its defaults reproduce core/out/results_q3_strict.json).
# WORLDS=playground runs the synthetic world only; the forest world needs REP_BENCH_DATA_DIR.
set -e
HERE="${0:A:h}"; ABM="$HERE/../core"; PY="${PYTHON:-python}"; O="$HERE/out"; mkdir -p "$O"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NPROC=${NPROC:-2}
step() { [ -f "$1" ] && { echo "skip $1"; return 0; }; shift_out="$1"; shift; env "$@" Q3S_OUT="$shift_out" "$PY" -I -B "$ABM/q3_strict.py" ${WORLDS:-forest,playground}; }
# 1. prior sensitivity: Thompson and UCB, f = 1, X = inf, both worlds, 10 seeds, 200 rounds
for P in 0.9 0.5 0.7; do step "$O/q3_prior_raw_$P.json" Q3S_CONFIGS=prior Q3S_PRIOR=$P; done
step "$O/q3_prior_raw_beta11.json" Q3S_CONFIGS=thompson Q3S_TS_PRIOR=beta11
"$PY" -I -B "$HERE/q3_r4_analyze.py" summarize "$O/q3_prior_summary.json" "$O"/q3_prior_raw_{0.9,0.5,0.7,beta11}.json
# 2. spectral width sweep: tuning seeds 100-102 (disjoint from the reported seeds), f = 1, 100 rounds, 3 x 3 grid
G=""; for L in 0.001 0.01 0.1; do for C in 0.1 1 10; do G="$G,spectral_ucb:$L:$C,spectral_ts:$L:$C"; done; done; G="${G#,}"
step "$O/q3_spectral_sweep_raw.json" Q3S_CONFIGS=spectral_f1 Q3S_SEED_LIST=100,101,102 Q3S_HORIZON=100 Q3S_SPEC_POINTS="$G"
"$PY" -I -B "$HERE/q3_r4_analyze.py" summarize "$O/q3_spectral_sweep_summary.json" "$O/q3_spectral_sweep_raw.json"
# 3. selected points, reported seeds 0-9, f in {0.1, 1}, X = inf, 200 rounds, per world
for W in forest playground; do
  PTS=$("$PY" -I -B "$HERE/q3_r4_analyze.py" select "$O/q3_spectral_sweep_summary.json" $W); echo "$W selected $PTS"
  WORLDS=$W step "$O/q3_spectral_tuned_raw_$W.json" Q3S_CONFIGS=spectral Q3S_SPEC_POINTS="$PTS"
done
"$PY" -I -B "$HERE/q3_r4_analyze.py" summarize "$O/q3_spectral_tuned_summary.json" "$O"/q3_spectral_tuned_raw_{forest,playground}.json
echo ALL DONE
