# freshwindow: Fresh-window length and a performance clause in the reserved slot (B3)

Worlds: both. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `freshwindow.py`: the simulation. Extends `lockin/`. One small JSON per (world, seed, policy, share, window) in `out/runs/`; finished jobs are skipped. `FW_TIERS` (job groups, see `tiers()`), `FW_SEEDS` (comma-separated seeds), `FW_HORIZON` (rounds after entry, 200 in the paper), `FW_OUT` (output directory, default `out`) select the jobs; `REP_BENCH_WORLDS=playground` keeps the synthetic jobs only.
- `analyze_freshwindow.py`: the paper's Table `freshwindow` (label `tab:freshwindow`). Standalone: it needs the outputs of `freshwindow.py` only. If `../lockin/out/parts/` or `../core/out/raw_q3_strict.json` exist it also compares the cells those groups ran (seeds 0 to 9) run by run and takes a seed from them only where every compared run was identical; without them it says so and uses its own runs. A table cell with no run stops it with the tier that produces the cell.

The synthetic half of the table (8 rows, 48 cells; 11 configurations, seeds 0..19, 200 rounds, 220 runs):

    REP_BENCH_WORLDS=playground NPROC=2 FW_TIERS=3 python -I freshwindow.py      # about 25 min at 2 processes
    REP_BENCH_WORLDS=playground python -I analyze_freshwindow.py                 # 1 s

Runtime: 22 of the 220 runs took 145 s at 2 processes here; the per-run times stored with the paper's run sum to 6,979 s, so allow up to an hour on a loaded machine.

Outputs, next to the scripts:
- `table_freshwindow.csv`: exactly the cells the paper prints (shortlisted with Wilson 95% interval, median rounds, quality difference with bootstrap interval, at X = 5 and X = inf), in the layout of `../results/paper_tables/freshwindow.csv`. The script compares the two cell by cell when the horizon is 200 and prints the count and every difference.
- `results_freshwindow.json` (all statistics, the comparisons), `tables_freshwindow.md` (all windows, pool diagnostics), `snippet_freshwindow.tex`, `fig_freshwindow.pdf`.

Smoke test (verified, synthetic world, clean copy, no `core/out`, no `lockin/out`):

    REP_BENCH_WORLDS=playground NPROC=2 FW_TIERS=3 FW_SEEDS=0,1 FW_HORIZON=40 python -I freshwindow.py     # 35 s
    REP_BENCH_WORLDS=playground python -I analyze_freshwindow.py

Status
- The analysis, run on the 220 stored synthetic runs behind the paper's table, gives all 48 synthetic cells as printed (0 differences), including the two rows "retaining slot (decile of logged)".
- `freshwindow.py` was rerun for seeds 0 and 1 at 200 rounds (22 runs): identical to the stored runs in every field except the timing. Seeds 2..19 were not rerun.
- Forest half: needs the private data (tiers 1, 2, 4 to 11); not run from this package. In the paper some forest cells take seeds 3 to 9 from `lockin/` and `core/`; without those outputs the same cells come from tier 9.
- Other tiers are not in the paper's table: 10 (shares 0.05 and 0.3), 12 (X = 20), 13 (synthetic seeds 20..49).
