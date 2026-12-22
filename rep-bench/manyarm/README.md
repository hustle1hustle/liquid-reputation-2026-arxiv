# manyarm: repairs of the spectral learners and subsample-then-explore baselines (B3)

Worlds: both. The scripts behind the paper's table with label `tab:spectralmanyarm`. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean. Forest world = SIMULATION SEEDED BY REAL DATA; synthetic graph = SYNTHETIC.

- `manyarm.py`: the simulation. Extends `StrictSim` of `core/q3_strict.py` (the newcomer design of the paper's table `q3`: psi = 1, newcomers stay fresh, ten equally good newcomers 0.05 above the best eligible incumbent, capacity cap, 200 rounds after entry). One JSON per (world, seed, configuration) in `out/runs/`; finished runs are skipped. Configurations: the spectral learners on the 50 or 200 smoothest eigenvectors, alone or with one indicator per newcomer or one coordinate shared by all fresh providers; UCB and Thompson sampling on a fixed subset of s providers per intent, drawn uniformly or with the arrivals included; and the reference rows (standing alone, Thompson sampling and UCB on all arms, the spectral learners at k = 50), which repeat runs of `core/q3_strict.py` so that this directory needs no output of another one.
- `analyze_manyarm.py`: the table. Reads `out/runs/` only. Worlds without runs give empty cells. It compares its cells with `../results/paper_tables/spectralmanyarm.csv` for every world that has runs and prints the count and every difference.

The synthetic half of the table (15 rows; 15 configurations, seeds 0..9, 200 rounds, 150 runs):

    NPROC=3 python -I manyarm.py playground        # tiers 2, 12, 14, 20
    python -I analyze_manyarm.py

Outputs, next to the scripts: `results_spectral_manyarm.json` (all statistics per world and configuration), `tables_spectral_manyarm.md`, `snippet_spectral_manyarm.tex`.

Smoke test (synthetic world, one seed, five rounds):

    MA_TIERS=2,20 MA_HORIZON=5 MA_SEEDS=1 MA_OUT=out_smoke NPROC=2 python -I manyarm.py playground

Options (environment): `MA_TIERS` (job groups, see `tiers()`; the default is the set behind the table for the world given), `MA_SEEDS` (default 10: seeds 0..9), `MA_HORIZON` (rounds after entry, 200 in the paper), `MA_OUT` (output directory, default `out`), `MA_DEADLINE` (epoch seconds after which no run starts), `NPROC` (default 3). `analyze_manyarm.py` reads `MA_OUT` and writes to `MA_DEST` (default: this directory).

Status: see `REPRODUCE.md`, group J. The forest half needs the private data:

    NPROC=3 python -I manyarm.py forest --data-dir /path/to/rep_web      # tiers 1, 10, 11, 13, 15, 16, 21, 22

It was not run from this package. The paper's forest cells come from the same code run before it was moved here, with the reference rows taken from the stored runs of `core/q3_strict.py` and, for seeds 10 to 19, of `freshwindow/`. Tiers 3 to 9 of `tiers()` were planned and are not in the table.
