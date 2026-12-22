# Reproducing Liquid Reputation

Run commands from the repository root in a disposable copy. Targets can overwrite saved results, figures and the notebook. Use Make and a Python 3.11 virtual environment with `requirements-py311.txt`. For Python 3.12 or later, use `requirements.txt` instead. Install the package and notebook dependencies with `python3 -m pip install -r requirements-py311.txt -e ".[notebook]"`.

## Check the abstract against stored results

```sh
(cd artifact/heldout && python3 -B heldout-recompute.py)
(cd artifact/honesty/report && python3 -B check_primary_independent.py)
```

1. **Returning ring.** In `artifact/heldout/summary_C.json`, read `dev[0]` for `tau2 cell R2=0 R3=SUB-200 (level) ring_share`. Multiply by 100 for 4.4%. Changing the switches to `R2=1 R3=off` gives 2.2% and `R2=1 R3=SUB-200` gives 20.8%.
2. **Probation.** The first command prints 13.7 and 23.0 percentage points from the same file (`tau2 I23 TS-all ring_share` and `tau2 I23 SUB-200 ring_share`, `heldout[0]`). For probation, multiply `rule[0]` in `artifact/heldout/tables_P1.json` by 100 for each of `I23 tau=2 TS` and `I23 tau=2 SUB`. Both round to 0.1 points. These are aggregate lookups. The per-seed runs behind these tables are absent.
3. **Honest continuation.** The second command checks stored trajectories against `cells.csv` and `entry.csv`. Preserve the relative links in `inputs/`. Expect 240 decisions and 120 entry rows per ranker. Read the second number in each `[support, overlap]` pair for supported cells with viable entry, known then unannounced end. SUB-200 gives 2 and 7, TS-all gives 0 and 0. The separate [history table](artifact/honesty/report/records.csv) contains the prior deals and successes of the selected provider at each branch point, for two rankers, 20 evaluation seeds and three lengths. Run `python3 -B artifact/honesty/report/check_histories.py` to check the ranges, states with at least L deals and secondary support counts. This checks stored results. It does not regenerate the pre-branch trajectories.
4. **LLM market.** Read [results_conf.json](artifact/llm_market/results_conf.json). In `means`, C1 uses repeat deals with exploration and C6 uses a random list. Their `success` rates in the preregistered window (rounds 6 to 30) are 90.9% and 66.8%. Their `success_all` rates over all 30 rounds are 81.4% and 61.3%. Under `primary`, multiply the mean of `H1 success C1 - C6` by 100 for 24.07 percentage points. H3 uses the same success window. H2 uses all 30 rounds. Exponentiate the mean of `H2 log USD/solved C1/C6` to obtain the geometric mean of the 16 paired cost ratios (0.328). Under `secondary`, multiply the mean of `H4 recycler task share C2 - C1` by 100 for the change in recyclers’ share of all tasks, −0.06 percentage points. `python3 -B artifact/llm_market/check_runs.py` recomputes this file, the taste, lock-in and two-seed results and Tables 37 and 38 from the raw runs. The itemized spending ledger is absent.

## Check arithmetic and consistency of released aggregates

Each command uses the released values. The notes identify the upstream files needed to reconstruct each result.

- **Market spend.** `python3 -B artifact/llm_market/verify_spend.py` checks the [list-price estimate](artifact/llm_market/SPEND.md) against the confirmation reading in `results_conf.json` and fixed values for taste and lock-in. Rounding each reading before summing gives USD 171.87. Rounding once gives USD 171.86. The release omits the itemized ledger.
- **Joint development results.** `python3 -B artifact/joint-dev/verify.py` checks the digest and displayed values of [six ring-share levels and two paired interactions](artifact/joint-dev/README.md) and recomputes the interaction means from the levels. Add `artifact/heldout/summary_C.json` as an argument to compare Run C. All eight development means agree within 1e-15, and four intervals differ at display precision. Repeating the extraction requires the archived `summary_joint.json`. Recomputing the intervals requires the original per-seed runs. Both are absent.
- **BOND and BASE.** `python3 -B review/claim-support/check.py` checks the BOND difference, the BASE date span and counts, and the rounded estimates and interval endpoints in [support.json](review/claim-support/support.json). Comparing the extracted fields and source hashes requires `--archive ROOT` and three files absent from the release (`results_lockin.json`, `R_results.json` and `REPORT.md`). The `sha256` keys in `support.json` give the paths relative to `ROOT`. [Both modes](review/claim-support/README.md) use stored estimates and intervals. Neither refits models or recomputes intervals.

Run the regression tests below in the project environment to check how baseline series and saved commands are selected. These tests use small fixtures and the released aggregates. They require no private graph.

```sh
python3 -B -m unittest -v joint.test_joint_loader tasks.real_fanout.test_baseline_command
```

For REP Web, [the task guide](tasks/real_fanout/README.md) explains the path placeholders in the six saved baseline commands. By default, `--att` restricts evaluation to users with dated awards. With `--all-users`, everyone present at the cutoff remains eligible. The `--att-snapshot` option changes the profile source separately.

## Run the benchmark and proof checks

- `make reproduce` runs three synthetic harness checks for predictive validity (B1), manipulation cost (B2) and newcomer ranking (B3) (10 seeds by default), draws the benchmark PNGs and executes the notebook. Run stages separately with `make results`, `make figures` and `make notebook`. Optional `make data` rebuilds the supplied synthetic parquet files from `artifact/graph/graph_export.json`.
- These checks exercise the harness on rep-synth. The paper reports separate experiments. The scorecard tables are included in the manuscript. The simulation harness behind the paper's simulated tables, with the plug-in package, the black-box attacker and the scorecard scripts, is in [`rep-bench/`](rep-bench/README.md). It runs on its own copy of the benchmark graph (`rep-bench/data/synthetic/`). `python3 -B rep-bench/tests/test_plugin.py` takes about three minutes, `sh rep-bench/scripts/scorecard_synthetic.sh` rebuilds the synthetic scorecard in about an hour, and [its guide](rep-bench/REPRODUCE.md) lists every table with its command.
- `(cd artifact/lean && lake build)` builds the modules imported by `Paper.lean`, including the probation counting results in `Paper/Probation.lean`. Use the pinned Lean 4.35.0 toolchain. Start from source and exclude generated `.lake/build/` from the distribution.
- REP Web records require a data use agreement (DUA, see `DATACARD.md`). With authorized files, run `REP_WEB_DIR=/path/to/forest make real ATT=/path/to/attestations` for the fanout baseline and effective dimension. Supply `att_asof_<T>.parquet` for each cutoff. The repository includes aggregate results under `tasks/real_fanout/`.
- Fresh forest simulations in `joint/run_joint.py` use `rep-bench/` and also require forest data (`REP_BENCH_DATA_DIR`). `python3 -B joint/test_joint.py` runs without it. The synthetic benchmark target does not run those simulations.

## Paper figures and PDFs

[Figure sources](FIGURE-SOURCES.md) maps all 11 supplied plots to their inputs. To redraw seven from saved summaries, including `fig_toy.pdf`, follow the [figure replay guide](figure-replay/README.md) and run this comparison from the repository root.

```sh
(cd figure-replay && python3 -B run.py ../paper-short/figures)
```

All seven matched the supplied PDFs pixel for pixel in RGB at 144 dpi. This checks rendering. The replay does not rerun the reference simulations or recalculate confidence intervals from source data.

The separate command `python3 -B paper-short/make_paper_figures.py` writes to `paper-short/figures/`. It draws `r1_lift.pdf` from bundled fanout results, outside the pixel comparison. Three further plots require external aggregates. Set the environment variables below to the indicated directories. Missing directories cause skips. The final listing includes pre-existing PDFs.

| PDF | Called by main() | Directory | Required relative files |
|---|---|---|---|
| r7_attack_credit.pdf | Yes | COA_DIR | delegation/rules_results.json |
| q1_sim.pdf | Yes | ABM_DIR | results_q1_forest.json, results_q1_playground.json |
| q4_sim.pdf | Yes | ABM_DIR | results_q4.json |
| r5_one_hop.pdf | No, fig_r5_one_hop() | COA_DIR | delegation/decay_results.json, review-ma/checks_results.json, valko-spectral/smoothness.json, refute-ml/r_f2.json |
| r6_generations.pdf | No, fig_r6_generations() | COA_DIR | valko-spectral/generations.json |
| q3_sim.pdf | No, fig_q3_sim() | ABM_DIR | results_q3.json |

With Python, pdfLaTeX, BibTeX and pdfinfo available, build both documents using the supplied figures. The second supplement pass reads the main document's cross-references.

```sh
(cd paper-short && sh build_supp.sh && sh build_main.sh && sh build_supp.sh)
```

Inspect both logs for unresolved references. `paper-short/check_main_numbers.py` checks manuscript text, separate from the numerical checks above.
