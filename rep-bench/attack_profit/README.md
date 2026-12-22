# attack_profit: Attack profit across mechanisms (B2)

Worlds: both. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `sim_profit.py forest|playground`: one job per seed; 10 warm-up rounds, then eight rings enter, buy at least cost and defect for 40 rounds. Mechanisms: `conserved`, `raw`, `tr_fixed`, `tr_open` (seed rules at mass 1 and 2), `eigentrust`, `sr_filter`, `review`, `stake_rank`; rings as hub (star) or clique. Class `MSim` is the place to add a mechanism.
- `analyze_profit.py`: expected profit over the (p, tau, x) grid, computed exactly from the stored selection counts; stake and slash, wash-review cost and recovered spend are applied here.
- `make_snippet.py`, `figs_profit.py`: tables and figures (they read the forest results).

Verified on the synthetic world:

    NPROC=2 A2_SEEDS=2 python -I sim_profit.py playground     # 29 s
    python -I analyze_profit.py                                # 3 s, writes results_profit_playground.json

On the synthetic world the open seed rules, the SybilRank filter and the validation runs are skipped (their seed rules are defined on forest facts).
