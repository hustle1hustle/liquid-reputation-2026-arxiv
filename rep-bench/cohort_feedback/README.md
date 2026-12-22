# cohort_feedback: Smoothness, effective dimension, and cohort releases (Section 9)

Worlds: forest / synthetic. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

SYNTHETIC, no data needed:
- `part3a_identifiability.py`: overlapping cohorts and identifiability by differencing (about 2 minutes).
- `part3c_tradeoff.py N [quick]`: regret, third-party reconstruction, release batching and delay under cohort releases. Verified: `COHORT_SEEDS=3 python -I part3c_tradeoff.py 30 quick` (19 s).

Forest (need `--data-dir`; `part1_smoothness.py` also needs `--aux-dir`):
- `a4common.py`, `part1_smoothness.py`, `part2_effdim.py`, `part3b_real_cells.py`.

`make_tables.py` renders the tables from all result files, so it needs the forest results too.
Run from inside this directory.
