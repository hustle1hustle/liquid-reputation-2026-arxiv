# Figure sources

The article and supplement use 11 distinct plots in `paper-short/figures/`. The two plots in the article appendix also appear in the supplement. All 11 PDFs are supplied for typesetting. Seven were redrawn and compared pixel by pixel. An eighth, `r1_lift`, has bundled inputs and a separate renderer. Three require external aggregates.

## Seven plots from saved summaries

The [figure replay guide](figure-replay/README.md) lists dependencies, tested versions and plotting conventions. Run from the repository root to redraw the seven plots and compare them with the supplied PDFs.

```sh
(cd figure-replay && python3 -B run.py ../paper-short/figures)
```

All seven pairs matched in dimensions and every RGB pixel at 144 dpi. PDF bytes can differ, and fonts and renderer versions can affect the comparison. A successful run writes the new PDFs to `figure-replay/generated/`. This checks the drawing step. It does not rerun the reference simulations, reconstruct graphs or recompute confidence intervals from the underlying runs.

TeX references below are relative to `paper-short/`. The summaries and scripts in this table are under `figure-replay/`.

| Plot and panels | TeX reference | Summary and renderer |
|---|---|---|
| b2_breakeven, thresholds by mechanism and delay at extraction levels 10 and 100 | sections-main/fig_breakeven.tex:4 and sections/q4.tex:235 | `b2.json`, `plot_b2.py` |
| b2_profit_surfaces, mean profits by detection probability and delay at extraction levels 1, 10 and 100 | sections/app_figures.tex:174 | `b2.json`, `plot_b2.py` |
| b3_discovery, shortlist time and quality | sections/app_figures.tex:161 | `points.json`, `plot_b3.py` |
| b3_headstart, top-20 shares and selections | sections/q3.tex:211 | `points.json`, `plot_b3.py` |
| fig_toy, frauds and break-even price | sections/freshstart.tex:288 in both documents | `toy.json` (81 sweep cells), `plot_toy.py` |
| q3_redesign, history scales and cumulative regret | sections/app_figures.tex:658 | `q3.json`, `plot_q3.py` |
| s9_kdistinct, regret and top-decile reconstruction error | sections/app_spectral.tex:252 | `kdistinct.json`, `plot_toy.py` |

## Four plots from the paper renderer

`paper-short/make_paper_figures.py` draws `r1_lift` from bundled fanout results. The seven-plot comparison excludes this figure. The other three plots below require external inputs.

| Plot and panels | TeX reference | Renderer and data |
|---|---|---|
| r1_lift, dated models and lift in AUC and AP | sections/app_figures.tex:668 | Lines 56-127 read results.json, results_snapshot_att.json, results_dated_snapshot_att.json and results_confound_check.json in tasks/real_fanout/. All four aggregate files are bundled. |
| r7_attack_credit, credit by depth | sections/app_figures.tex:681 | Lines 229-271 use COA_DIR/delegation/rules_results.json for the weight and reference checks on three formulas. External. |
| q1_sim, spawning, seeded and synthetic costs | sections/q1.tex:88 | Lines 288-332 read results_q1_forest.json and results_q1_playground.json under ABM_DIR. External. |
| q4_sim, simulated and approximate thresholds in two worlds | sections/q4.tex:113 | Lines 364-391 read ABM_DIR/results_q4.json. External. |

Run the command below from the repository root in a disposable copy. It overwrites matching PDFs. Set `COA_DIR` and `ABM_DIR` to the corresponding aggregate directories when available. Unset directories cause skips. Incomplete directories can raise errors. The final listing includes pre-existing PDFs (lines 395-402). To identify fresh output, use a separate copy with an initially empty `paper-short/figures/` directory.

```sh
python3 -B paper-short/make_paper_figures.py
```

## Other assets

Neither document includes the four additional PDFs in `paper-short/figures/` named `b2_rstar`, `b2_sensitivity`, `b3_freshwindow` and `s9_regret_reconstruction`.

`make figures` runs the separate benchmark scripts for hero, q3_newcomers and q1_collapse (Makefile lines 20-23). They read results.json from tasks/real_fanout, tasks/cold_start and tasks/manipulation_cost respectively. The task PNGs lift.png and sigma_rho.png come from plot() in tasks/predictive_validity/baseline.py and tasks/cold_start/baseline.py. The burn_boundary.png plot comes from tasks/manipulation_cost/burn.py. These assets are separate from the 11 paper plots.
