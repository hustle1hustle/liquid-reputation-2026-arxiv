"""Single entry point: runs every step of the core simulation in order.

Run from inside this folder:
    python -I run_all.py [--quick] [--nproc N]

Steps: calibration -> Q1 static (forest seeded by real data + SYNTHETIC playground, incl. joint-proof
cost and collusion gain) -> spawn demonstration -> Q4 -> Q2/matching (forest) -> Q3 (both) ->
Q2/matching (playground, incl. joint vs single matching) -> aggregation -> figures -> Q3 exposure baselines
(q3_exposure.py, horizon env Q3X_HORIZON, default 200) -> Q3 regret vs oracle (q3_regret.py, 10 seeds) -> Q3 strict redesign (q3_strict.py, 10 seeds) -> Q4 boundary -> checks.
The forest steps need --data-dir (or REP_BENCH_DATA_DIR); see datapaths.py.
Outputs go to out/ and figures/. --quick uses 2 seeds (smoke test; it overwrites out/ with 2-seed numbers). Exits nonzero if any step fails. Step timings are written to out/runtime.json.
"""
import subprocess, sys, os, time, json, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
sys.path.insert(0, HERE)
import datapaths   # reads --data-dir / --aux-dir into the environment for the steps below


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds, for smoke tests")
    ap.add_argument("--nproc", type=int, default=9)
    a = ap.parse_args()
    env = dict(os.environ, ABM_SEEDS="2" if a.quick else "20", NPROC=str(a.nproc),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    steps = [
        ("calibration", ["calibrate.py"]),
        ("q1_static", ["q1_static.py"]),
        ("spawn_demo", ["spawn_demo.py"]),
        ("q4", ["dyn.py", "q4"]),
        ("forest_main", ["dyn.py", "forest_main"]),
        ("q3", ["dyn.py", "q3"]),
        ("playground_main", ["dyn.py", "playground_main"]),
        ("analyze", ["analyze.py"]),
        ("figures", ["figures.py"]),
        # added 2026-11-04: exposure baselines + long horizon, Q4 boundary, checks of quoted figures
        ("q3_exposure", ["q3_exposure.py"]),
        ("analyze_q3_exposure", ["analyze_q3_exposure.py"]),
        # regret curves vs an oracle (10 seeds, env Q3R_SEEDS; Q3R_WHITEWASH=both adds the attacker condition)
        ("q3_regret", ["q3_regret.py"]),
        ("analyze_q3_regret", ["analyze_q3_regret.py"]),
        # strictly better newcomers, history-scale and exit-threshold sweep, spectral bandits, capacity-capped oracle
        ("q3_strict", ["q3_strict.py"]),
        ("analyze_q3_strict", ["analyze_q3_strict.py"]),
        ("q4_boundary", ["q4_boundary.py"]),
        ("checks_q1", ["checks_q1.py"]),
    ]
    t_all = time.time(); times = {}
    for name, cmd in steps:
        t0 = time.time()
        print(f"[run_all] {name} ...", flush=True)
        r = subprocess.run([PY, "-I", "-u"] + cmd, cwd=HERE, env=env)
        times[name] = round(time.time() - t0, 1)
        if r.returncode != 0:
            print(f"[run_all] FAILED at {name} (exit {r.returncode})", file=sys.stderr)
            sys.exit(r.returncode or 1)
    times["total_before_report"] = round(time.time() - t_all, 1)
    with open(os.path.join(HERE, "out", "runtime.json"), "w") as f:
        json.dump({"mode": "quick" if a.quick else "full", "seeds": int(env["ABM_SEEDS"]), "nproc": a.nproc,
                   "seconds": times, "source": "run_all.py"}, f, indent=1)
    print(f"[run_all] done in {time.time() - t_all:.0f} s", flush=True)


if __name__ == "__main__":
    main()
