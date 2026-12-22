# core: Simulation core

Worlds: both. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

Files
- `common.py`: constants, the standing operator (personalised PageRank with dropped dangling mass), transport rules (`rule_mult`, `spawn_honest`), the latent quality model and its calibration, bootstrap intervals.
- `datapaths.py`: where data are found; `--data-dir`, `--aux-dir` (see the top-level README).
- `worlds.py`: the two worlds. `forest_world` (simulation seeded by real data, needs the private forest) and `playground_world` (SYNTHETIC, reads `data/synthetic/graph_export.public.json`).
- `sim.py`: the agent loop (`Sim`): requests, shortlist, choice, outcomes, coalitions, detection and revocation.
- `q1_static.py`, `checks_q1.py`, `edge_price_q1.py`: least-cost acquisition of standing (B2, exact).
- `dyn.py`: B1 in simulation, matching quality, the first newcomer design, break-even runs (`dyn.py forest_main | playground_main | q3 | q4`).
- `q3_exposure.py`, `q3_regret.py`, `q3_strict.py`: exploration policies and newcomer discovery (B3).
- `q4_boundary.py`: closed-form break-even against simulation.
- `analyze.py`, `analyze_q3_*.py`, `figures.py`: aggregation, tables, figures.
- `calibrate.py`: recomputes the calibration from the forest (forest only).
- `run_all.py`: every step in order; `--quick` for 2 seeds. Needs the forest for the forest steps.
- `MODEL.md`: the model and its assumptions.

Synthetic-world commands (verified):

    NPROC=2 ABM_SEEDS=2 python -I dyn.py playground_main 2
    NPROC=2 Q3S_SEEDS=2 python -I q3_strict.py playground      # about 9 minutes

`q1_static.py` and `dyn.py q3 | q4` cover both worlds in one call; set `REP_BENCH_WORLDS=playground` to run the synthetic half without the data. `analyze.py q1` then writes `out/results_q1_playground.json` and skips the forest half.
Outputs go to `out/` (created on first run).
