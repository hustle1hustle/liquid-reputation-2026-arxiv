# Reproducing the paper from this package

For a reproduction pass in which several independent readers (or agents) each rebuild one group of
results from a clean copy of the package, with the network and the private data denied, and compare
with the paper digit by digit.

## Table and figure numbers

Numbers are those of the supplementary results released with the paper (`liquid-reputation-supp.pdf`,
built on 2026-11-12), which holds every table and figure, numbered S1, S2 and so on; they are taken label by
label from the `.aux` file of that build. The paper's own appendix repeats the main tables under its own
numbers, and the label in this guide identifies each. Every number in this guide is
written next to its LaTeX label, as in Table S27 (`tab:profitrefsyn`) or Figure S1 (`fig:q1sim`). A
table and a figure can share the part after the prefix (`q1sim`, `q3`, `r1`, `kdistinct`), so the
prefix is always given. If a number and a label ever disagree, the label is right. The files in
`results/paper_tables/` are named by the label without the prefix (`profitrefsyn.csv`).

Labels of earlier builds that are no longer in the paper have no row here.
The summary table of the paper's introduction restates numbers of other tables and has no row here.

## Which reproduction pass covered what

Two passes were made from clean copies of the package, with the network and the private data
denied. They did not cover the same groups, and two groups were added after both. Every item below
carries one of three statuses, in the column "pass" of the inventory in section 1 and in the
group tables of section 2:

- **pass of 2026-11-11, pinned versions**: groups A to E. Python 3.14.6, numpy 2.5.4, scipy 1.18.1,
  built offline; the paper's seed sets; raw per-seed outputs compared leaf by leaf with the stored
  outputs behind the paper.
- **earlier pass, other versions**: groups F to H. The cohort simulators (F, G) on Python 3.12.13
  with numpy 2.5.1 and the fresh-window design (H) on Python 3.9.6 with numpy 2.0.2, compared with
  the paper at printed precision. Bit-for-bit equality was not checked. Not rerun in the pass of
  2026-11-11.
- **none yet**: everything added after the two passes. Group I, the plug-in scorecard:
  Table S19 (`tab:scorecardpublic`) and Table S37 (`tab:scorecardpublicb2`), and with the forest
  Table S38 (`tab:scorecardforestbb`) and Table S39 (`tab:scorecardforestbbb2`), including its rerun
  after the repairs of the information barrier, of the attack world and of the attacker's goal,
  and its second rerun after the repairs that followed an audit of those (group I).
  Group J, the many-arm table: Table S14 (`tab:spectralmanyarm`). And the two changed lines noted
  below. Their numbers were produced once, by the authors' own
  runs, on the machine and versions of the pass of 2026-11-11. No independent reader has rebuilt
  them.

No forest-world simulation was run from this package in either pass.

## Notes from the reproduction passes (2026-11-11)

- The earlier pass gave one reader to each of the eight groups, with no prepared environment.
  Groups A to E stopped at `import numpy` (the setup needs the network once) and computed nothing.
  The cohort simulators of groups F and G and the fresh-window design of group H ran, on other
  interpreters and library versions than the pinned ones (Python 3.12.13 with numpy 2.5.1 for F
  and G; Python 3.9.6 with numpy 2.0.2 for H). 13 items were compared, all equal to the paper at
  printed precision. Bit-for-bit equality was not checked in that pass. Two of the 13 items (a
  table with delays and a figure) have since been dropped from the paper.
- The pass of 2026-11-11 ran groups A to E in full, with the paper's seed sets, in the pinned environment
  (Python 3.14.6, numpy 2.5.4, scipy 1.18.1) built offline. 445 cells compared: 441 bit-identical
  to the stored values behind the paper, 1 equal at printed precision, 3 different. The three
  differences were corrected in the paper: the share of selections of Thompson sampling in the text
  of the newcomer section (now 35%), the regret of the capacity-capped oracle on the synthetic
  graph in Table S11 (`tab:q3`) (now -0.004), and the lower end of one Monte Carlo range in
  Appendix D.3 (now given as "about 1.2").

What a reader should know:

- Three analyses draw from one random generator that is shared with the forest-world block:
  `core/analyze.py q4`, `core/q4_boundary.py` and `referral/q3_r4_analyze.py summarize`. In a
  public-only run the synthetic block receives a different part of the random stream. For the two
  `q4` scripts the Monte Carlo means and interval ends then match the stored values to about two
  digits, not bit for bit (652 of 3,436 leaves of the synthetic block of `results_q4.json`
  differed, by at most 0.8% in relative terms); the counts of cells and the break-even values did
  not move. For the prior summary the means and counts were identical and 24 interval ends
  differed; none of those intervals is printed in the paper. Everything else in groups A to E was
  bit-identical.
- Group A needs `python -I q4_boundary.py` (from `core/`, after `analyze.py q4`) for the counts of
  cells near and far from break-even. In the pass of 2026-11-11 it wrote its result file correctly and
  then stopped in its last print line for lack of the forest block. That line was changed
  afterwards so that it no longer needs the forest block; the changed line has not been run in a
  pass. The result file is written before that line in either version.
- In the pass of 2026-11-11 `core/analyze_q3_strict.py` wrote its result file and then stopped because
  `core/figures/` did not exist. The script now creates the directory itself; that change has not
  been run in a pass either. `mkdir -p figures` before the command has the same effect.
- The part files of group D carry two timing fields, `seconds` and `seconds_entry`. Exclude both
  from a leaf-by-leaf comparison.
- An offline environment can be built from an existing one that holds the pinned versions; no
  download is needed in that case.

## 0. Rules for a reproduction run

Setup, once per reader:

```sh
cp -R rep-bench /some/empty/dir/rep-bench && cd /some/empty/dir/rep-bench
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # needs the network once
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg NPROC=2 REP_BENCH_WORLDS=playground
```

- Run every script from inside its own directory, with `python -I`.
- Do not set `REP_BENCH_DATA_DIR`. The synthetic world is called `playground` on the command line.
- Seeds are fixed in the code: seed lists are `0..19` (20 seeds) or `0..9` (10 seeds) as stated per
  item; `configs/seeds_and_grids.json` lists them. Results do not depend on `NPROC` (each job
  derives its random streams from its own seed).
- Comparison rule. Counts, seed counts and integer cells: exact. Means, shares, correlations and
  interval ends: equal to the paper after rounding the regenerated value to the precision printed
  in the paper. "n.r." and dashes in the paper are not compared. The paper's printed cells are in
  `results/paper_tables/<label without prefix>.csv`.
- Intervals are 95% percentile bootstrap intervals over seed means, drawn with a fixed generator
  seed in the analysis scripts. For the three analyses named in the notes above, a public-only run
  does not reproduce the stored interval ends exactly.
- Runtimes. For groups A to E they are the wall-clock times measured in the pass of 2026-11-11 at 3
  processes (`NPROC=3`) on macOS, Apple silicon. For groups F, G and H they are the runtimes
  stored with the original runs or estimates, as marked.
- For groups I and J the runtimes are those of the authors' runs at 3 processes, measured.
- Status words, used per item in the group tables:
  - "bit-identical": in the pass of 2026-11-11 the raw per-seed output of the command was identical, leaf
    by leaf, to the stored output behind the paper for the full seed set (timing fields excluded),
    and the printed cells equal the paper.
  - "equal at printed precision": the regenerated value equals the paper after rounding to the
    printed precision; bit-for-bit equality was either not checked or does not hold.
  - "corrected in the paper": the pass found a difference and the paper was changed to the
    regenerated value.
  - "not run in either pass": neither pass ran the command or compared the item.
  - "none yet": the item was added after both passes; what the authors checked themselves is
    stated, and it is not a reproduction by an independent reader.
- Python 3.12 is the minimum that `requirements.txt` states. Bit-for-bit equality was obtained on
  Python 3.14.6 only, on macOS (Apple silicon), with the versions in `requirements.txt`. On another
  interpreter, platform or library version, the comparison rule above (printed precision) is the
  claim, not bit-for-bit equality.

## 1. Every table and figure of the paper

One row per label of the paper (53 table labels, 10 figure labels).

World: REAL = real data (aggregates); FOREST = simulation seeded by real data (the forest world);
SYN = the synthetic graph in `data/synthetic/`; SIM = standalone synthetic simulator (no graph
data); DESC = descriptive, no computation.

Public: can the item be regenerated from this package alone. "yes"; "part" (the synthetic half or
the synthetic panels only, as stated); "no, forest" (the script is in the package and needs the
private forest); "no, no script" (no script in the package regenerates it); "n/a" (descriptive).
Items that are not "yes" are listed with their reason in section 3.

Pass: which reproduction pass covered the public part of the item ("2026-11-11" = the pass of
2026-11-11 on the pinned versions; "earlier" = the earlier pass on other versions, at printed
precision; "none yet" = added after both passes; "none" = not public, so no pass could cover it).

### Tables

| no. | label | world | public | where | pass |
|---|---|---|---|---|---|
| S1 | `tab:protocol` | DESC | n/a | section 3.4 | n/a |
| S3 | `tab:provenance` | DESC (how the real export was produced) | n/a | section 3.4 | n/a |
| S4 | `tab:outcomes` | REAL | no, no script | section 3.3 | none |
| S5 | `tab:r1` | REAL | no, no script | section 3.3 | none |
| S6 | `tab:quality` | REAL | no, no script | section 3.3 | none |
| S7 | `tab:q1sim` | FOREST | no, forest | section 3.1 | none |
| S8 | `tab:profitref` | FOREST | no, forest | section 3.1 | none |
| S9 | `tab:rstar` | FOREST | no, forest | section 3.1 | none |
| S10 | `tab:reentrymain` | FOREST | no, forest | section 3.1 | none |
| S11 | `tab:q3` | FOREST and SYN | part: synthetic half | group C; section 3.2 | 2026-11-11 |
| S12 | `tab:lockin` | FOREST and SYN | part: synthetic half | group D; section 3.2 | 2026-11-11 |
| S13 | `tab:freshwindow` | FOREST and SYN | part: synthetic half | group H; section 3.2 | earlier |
| S15 | `tab:smoothness` | REAL | no, forest | section 3.1 | none |
| S16 | `tab:effstruct` | REAL graph (first row), hypothetical graphs on the same nodes | no, forest | section 3.1 | none |
| S17 | `tab:leak` | SIM | yes | group F | earlier |
| S18 | `tab:scorecard` | FOREST | no, forest | section 3.1 | none |
| S20 | `tab:smoothness-control` | REAL graph with synthetic labels | no, no script | section 3.3 | none |
| S21 | `tab:replay2` | REAL graph, simulated bandit | no, forest | section 3.1 | none |
| S22 | `tab:kdistinct` | SIM | yes | group G | earlier |
| S23 | `tab:verifier` | REAL | no, no script | section 3.3 | none |
| S24 | `tab:qualityfc` | REAL | no, no script | section 3.3 | none |
| S25 | `tab:sellabels` | FOREST and SYN | part: synthetic half | group D; section 3.2 | 2026-11-11 |
| S26 | `tab:profitmech` | FOREST | no, forest | section 3.1 | none |
| S27 | `tab:profitrefsyn` | SYN | yes | group A | 2026-11-11 |
| S28 | `tab:reentry` | FOREST | no, forest | section 3.1 | none |
| S29 | `tab:reentrycstar` | FOREST | no, forest | section 3.1 | none |
| S30 | `tab:profitratio` | FOREST | no, forest | section 3.1 | none |
| S31 | `tab:milksel` | FOREST | no, forest | section 3.1 | none |
| S32 | `tab:milkprofit` | FOREST | no, forest | section 3.1 | none |
| S33 | `tab:scorecardb2` | FOREST | no, forest | section 3.1 | none |
| S34 | `tab:scorecardb13` | FOREST | no, forest | section 3.1 | none |
| S35 | `tab:scorecardsens` | FOREST | no, forest | section 3.1 | none |
| S36 | `tab:scorecardsyn` | SYN | yes | group E | 2026-11-11 |
| S19 | `tab:scorecardpublic` | SYN | yes | group I | none yet |
| S37 | `tab:scorecardpublicb2` | SYN | yes | group I | none yet |
| S38 | `tab:scorecardforestbb` | FOREST | no, forest | section 3.1 | none |
| S39 | `tab:scorecardforestbbb2` | FOREST | no, forest | section 3.1 | none |
| S40 | `tab:probe` | SYN and FOREST | part: synthetic half, `sh scripts/probe_synthetic.sh` (60 views; `plugin/probe_table.py`); the forest half needs the data (`python -I plugin/probe_table.py forest --data-dir D`) | group I; section 3.1 | none yet |
| S2 | `tab:limits` | SYN | yes: `sh scripts/limits_synthetic.sh` (the audit's rules in `plugin/limits.py`, 2 seeds) | group I | none yet |
| S14 | `tab:spectralmanyarm` | FOREST and SYN | part: synthetic half | group J; section 3.2 | none yet |
| S41 | `tab:card` | DESC | n/a | section 3.4 | n/a |
| S42 | `tab:sweep` | FOREST | no, forest | section 3.1 | none |
| S43 | `tab:q4dis` | FOREST | no, forest | section 3.1 | none |
| S44 | `tab:op3` | SIM | yes | group G | earlier |
| S45 | `tab:profitsens` | FOREST | no, forest | section 3.1 | none |
| S46 | `tab:q1ref` | FOREST | no, forest | section 3.1 | none |
| S47 | `tab:q1base` | FOREST | no, forest | section 3.1 | none |
| S48 | `tab:q1sens` | FOREST | no, forest | section 3.1 | none |
| S49 | `tab:q3prior` | FOREST and SYN | part: synthetic half | group E; section 3.2 | 2026-11-11 |
| S50 | `tab:effdim` | REAL | no, no script | section 3.3 | none |

### Figures

The paper's figure files are drawn by a script of the paper repository that is not in this
package. For the public figures, what can be reproduced is the data behind the figure (a result
file), and in some cases a figure of the same content drawn by a script of the package. Compare
the data.

| no. | label | world | public | where | pass |
|---|---|---|---|---|---|
| S1 | `fig:q1sim` | (a), (b) FOREST; (c) SYN | part: panel (c) | group A; section 3.2 | 2026-11-11 |
| S2 | `fig:q4sim` | (a) FOREST; (b) SYN | part: panel (b) | group A; section 3.2 | 2026-11-11 |
| S3 | `fig:breakeven` | FOREST | no, forest | section 3.1 | none |
| S4 | `fig:headstart` | left FOREST; right SYN | part: right column | group D; section 3.2 | 2026-11-11 |
| S5 | `fig:kdistinct` | SIM | yes (data) | group G | earlier (data only; the drawn figure in no pass) |
| S6 | `fig:discovery` | top FOREST; bottom SYN | part: bottom row | group D; section 3.2 | 2026-11-11 |
| S7 | `fig:profitsurf` | FOREST | no, forest | section 3.1 | none |
| S8 | `fig:q3` | (A), (C) FOREST; (B), (D) SYN | part: panels (B), (D) | group C; section 3.2 | 2026-11-11 |
| S9 | `fig:r1` | REAL | no, no script | section 3.3 | none |
| S10 | `fig:credit` | closed form (no data) | no, no script | section 3.3 | none |

Count of the 61 rows by class: yes 8 (7 tables, 1 figure); part 11 (6 tables, 5 figures); no,
forest 27 (25 tables, 2 figures); no, no script 9 (7 tables, 2 figures); n/a 6 (the 6 labels of
the 4 descriptive tables). By pass, for the 19 rows with a public part: 2026-11-11: 11; earlier: 5; none yet: 3.

### Numbers in the text that come from the synthetic graph

| where in the paper | number | group |
|---|---|---|
| Appendix D.2 ("B2 on the synthetic graph"), section 6 and Appendix E | 24,946 [19,022, 31,060] USD (single spend signal), 77 [55, 99] USD and 770 [550, 990] USD (joint score), collusion gains | A |
| sections 7.2 and 7.3, Appendix D.3 | break-even cells and counts of (p, tau) cells on the synthetic graph; the values plotted in Figure S2 (`fig:q4sim`), panel (b) | A |
| section 5.5, simulated B1 on the synthetic graph | nested AUC gain -0.001 [-0.003, 0.002]; matching quality 0.574, 0.457, 0.459 | B |
| section 8.1, "Synthetic world" paragraph | shortlist counts, shares, quality | C |
| section 8.2, lock-in, head start and delayed feedback | shares, counts, rounds | D |
| Appendix E, prior sensitivity paragraph | seeds of 10 | E |

## 2. Groups of publicly reproducible items

Ten groups, A to J. Each is self-contained: its commands in order, its outputs, and the paper
cells the outputs correspond to. Paths are relative to the package root. Together the ten groups
cover the rows marked "yes" and the synthetic part of the rows marked "part" in section 1.

| group | tables | figures | passes |
|---|---|---|---|
| A | Table S27 (`tab:profitrefsyn`) | Figure S1 (`fig:q1sim`) panel (c); Figure S2 (`fig:q4sim`) panel (b) | pass of 2026-11-11, pinned versions, full |
| B | none (text only) | none | pass of 2026-11-11, pinned versions, full |
| C | Table S11 (`tab:q3`), synthetic half | Figure S8 (`fig:q3`) panels (B), (D) | pass of 2026-11-11, pinned versions, full |
| D | Table S12 (`tab:lockin`) and Table S25 (`tab:sellabels`), synthetic halves | Figure S4 (`fig:headstart`) right column; Figure S6 (`fig:discovery`) bottom row | pass of 2026-11-11, pinned versions, full |
| E | Table S36 (`tab:scorecardsyn`); Table S49 (`tab:q3prior`), synthetic half | none | pass of 2026-11-11, pinned versions, full |
| F | Table S17 (`tab:leak`) | none | earlier pass, other versions |
| G | Table S22 (`tab:kdistinct`); Table S44 (`tab:op3`) | Figure S5 (`fig:kdistinct`) | earlier pass, other versions, in part (the drawn figure in no pass) |
| H | Table S13 (`tab:freshwindow`), synthetic half | none | earlier pass, other versions, through a driver (the two commands as written in no pass) |
| I | Table S19 (`tab:scorecardpublic`); Table S37 (`tab:scorecardpublicb2`) | none | none yet |
| J | Table S14 (`tab:spectralmanyarm`), synthetic half | none | none yet |

### Group A. Attack profit and acquisition cost on the synthetic graph (161 s measured)

Items (6): 1 table, Table S27 (`tab:profitrefsyn`); 2 figure panels, Figure S1 (`fig:q1sim`) panel
(c) and Figure S2 (`fig:q4sim`) panel (b); 3 sets of numbers in the text (acquisition cost,
Appendix D.2 and section 6; break-even cells, section 7.2 and Appendix D.3; profitable cells and
sign changes on the synthetic graph, section 7.3).

```sh
cd attack_profit
A2_SEEDS=20 python -I sim_profit.py playground      # seeds 0..19; out/raw_playground_seedNN.json; 85 s
python -I analyze_profit.py                         # results_profit_playground.json; 7 s
cd ../core
python -I q1_static.py                              # seeds 0..19; out/raw_q1_playground.json; 34 s
python -I analyze.py q1                             # out/results_q1_playground.json; 1 s
python -I dyn.py q4                                 # seeds 0..19; out/raw_dyn_q4.json; 32 s
python -I analyze.py q4                             # out/results_q4.json; 1 s
python -I q4_boundary.py                            # out/results_q4_boundary.json; 1 s; see the notes
```

| output | paper cells | status |
|---|---|---|
| `attack_profit/results_profit_playground.json` | Table S27 (`tab:profitrefsyn`), all 66 cells (expected profit per mechanism at p = 0.1, x = 10, tau in 0, 2, 10; ring spend; return). Section 7.3: 28 of 42 cells at x = 10 and the two sign changes (3 cells) | bit-identical (20 raw seed files and the aggregate file) |
| `core/out/results_q1_playground.json`, list `cost` | 24,946 [19,022, 31,060]: entry `mode = spend, rule = b, g = 10, m = 10, target = top1`. 77 [55, 99]: `mode = joint_consistent` or `joint_free`, `c_band = 10`, same rule, g, m, target. 770 [550, 990]: `c_band = 100`. Figure S1 (`fig:q1sim`) panel (c): the `cost` entries against m (9 points) | bit-identical (raw file and aggregate file) |
| same file, list `collusion` | the gains 7.1, 27.5, 36.2: `mode = joint_free`, `c_band = 10`, `B = 5000`, `m = 1, 10, 100`. 37.1 and 37.0: `mode = spend`, `B = 5000`, `m = 1` and `m = 100` | bit-identical |
| `core/out/results_q4.json`, key `playground` | Figure S2 (`fig:q4sim`) panel (b): 24 break-even values and the two title values (C = 330, beta = 4.5) | equal to the stored values and to the paper (26 values). The raw file `raw_dyn_q4.json` is bit-identical; the Monte Carlo means of this result file are not, see the notes |
| `core/out/results_q4.json` and `core/out/results_q4_boundary.json`, key `playground` | section 7.2 and Appendix D.3, 17 cells: C = 330 [176, 517]; beta = 4.54 [3.94, 5.19]; deterrence thresholds; the counts 14 of 19, 15 of 19, 119 and 122 of 126, 105 of 107, 107 of 107, 6 of 42; the disagreement cells | 15 cells equal to the stored values and to the paper; 1 equal at printed precision (upper end of the revenue range, 1.56; rerun 1.5594, stored 1.5595); 1 corrected in the paper (lower end of the same range: stored 1.1933, public-only rerun 1.1969; the paper now says "about 1.2") |

### Group B. Simulated B1 and matching on the synthetic graph (187 s measured)

Items (1): 1 set of numbers in the text of section 5.5 (4 cells: the nested AUC gain with its
interval, and matching quality 0.574, 0.457, 0.459). No table and no figure. The same gain is
printed in the first row of Table S36 (`tab:scorecardsyn`), which group E regenerates from its own
runs.

```sh
cd core
python -I dyn.py playground_main                    # seeds 0..19, 200 jobs; out/raw_dyn_playground_main.json; 186 s
python -I analyze.py dyn_main                       # out/results_q2_matching.json; 1 s
```

| output | paper cells | status |
|---|---|---|
| `core/out/raw_dyn_playground_main.json`, runs with `rule = b, attack = false, mode = joint, kappa = 0`, field `q2_nested_delta` | mean over the 20 seeds = -0.001 (stored value -0.000711); interval [-0.003, 0.002] in `results_q2_matching.json`, key `playground`, list `q2`, entry with the same four settings, `nested_delta` | bit-identical (all 200 runs and the synthetic block of the result file) |
| `core/out/results_q2_matching.json`, key `playground` | matching quality 0.574, 0.457, 0.459 | bit-identical |

### Group C. Newcomer design on the synthetic graph (868 s measured)

Items (4): 1 table half, Table S11 (`tab:q3`), synthetic half; 2 figure panels,
Figure S8 (`fig:q3`) panels (B) and (D); 1 set of numbers in the text (the "Synthetic world"
paragraph of section 8.1).

```sh
cd core
Q3S_SEEDS=10 python -I q3_strict.py playground      # seeds 0..9, 180 runs; out/raw_q3_strict.json; 866 s
python -I analyze_q3_strict.py                      # out/results_q3_strict.json and two figures; 2 s; see the notes
```

| output | paper cells | status |
|---|---|---|
| `core/out/raw_q3_strict.json`, runs with `kind = playground`, and `core/out/results_q3_strict.json` | Table S11 (`tab:q3`), synthetic half, 44 cells: per policy, "top 20" = number of seeds whose `ttt_top20["200"]` is not null, at `hscale` 0.1 and 1; rank = mean over seeds of `best_rank_end["200"]`; quality = mean over seeds of (sum of `p_sum` over sum of `n_sel`); regret = mean over seeds of (sum of `regret` over sum of `n_sel`); rows marked X = 5 are the runs with `exit = 5`. These are the definitions of `analyze_q3_strict.py` | 43 cells bit-identical (all 180 runs and the synthetic block of the result file); 1 corrected in the paper (regret of the capacity-capped oracle: the paper printed 0, the stored and regenerated value is -0.004, which the paper now prints) |
| `core/out/results_q3_strict.json`, key `playground` | section 8.1, 13 cells: b_max 0.894; 123 incumbents within 0.05 (mean of `n_incumbents_ge_bmax_minus_005`); 147 interactions (mean of `top20_hist_median` over the runs at `hscale` 0.1); capacity 9; shortlist counts; shares of selections; quality 0.438 against 0.412; about 24 selections (`newcomer_selections` of `reserve10` at `hscale` 1); 5.8% and 10.3% (least and greatest `nc_attr_share` over all configurations) | 12 cells bit-identical; 1 corrected in the paper (share of selections of Thompson sampling at psi = 1: the paper printed 34%, the stored and regenerated value is 0.348, and the paper now prints 35%) |
| same file | Figure S8 (`fig:q3`) panel (B), 15 points; panel (D), 7 curves with band over 200 rounds | bit-identical (22 items) |

### Group D. Lock-in, selective labels, head start, discovery (704 s measured)

Items (5): 2 table halves, Table S12 (`tab:lockin`) and Table S25 (`tab:sellabels`), synthetic
halves; 2 figure parts, Figure S4 (`fig:headstart`) right column and Figure S6 (`fig:discovery`)
bottom row; 1 set of numbers in the text of section 8.2 (13 cells, among them the delayed-feedback
sentence).

```sh
cd lockin
python -I lockin.py playground                      # seeds 0..9, parts A, B, C, D; out/parts/playground_<seed>_<part>.json; 700 s
python -I analyze_lockin.py                         # results_lockin.json, snippet_lockin.tex, tables, fig_*.pdf; 4 s
python -I show.py                                   # headline numbers; under 1 s
```

Part A: standing, reserved slot 10%, Thompson sampling. Part B: reserved share 1%, 2%, 5%, 20%.
Part C: head start. Part D: delay of 5 and 20 rounds. 40 part files, 140 runs.
`snippet_lockin.tex` holds the rows of the two tables as printed.

| output | paper cells | status |
|---|---|---|
| `lockin/out/parts/playground_<seed>_A.json`, `_B.json`; `lockin/results_lockin.json` | Table S12 (`tab:lockin`), synthetic half (49 cells and the header value 2,582); Table S25 (`tab:sellabels`), synthetic half (42 cells); Figure S6 (`fig:discovery`), bottom row (35 values) | bit-identical |
| `lockin/out/parts/playground_<seed>_C.json`; rows `head` of `results_lockin.json` (`effect_max_vs_zero_end`, `sel_mean`) | Figure S4 (`fig:headstart`), right column (30 points) | bit-identical |
| `lockin/out/parts/playground_<seed>_D.json`; rows `delay` of `results_lockin.json` (`rounds_minus_d0`) | delayed feedback, text of section 8.2 (6 and 23 rounds) | bit-identical |
| `lockin/results_lockin.json` | the other numbers of section 8.2 (13 cells in all, with the delay numbers) | bit-identical. The top-20 turnover is 0.205 exactly and is printed as 21% (half-up rounding) |

All 40 part files and the synthetic block of `results_lockin.json` were identical to the stored
originals, timing fields excluded (170 cells).

### Group E. Scorecard on the synthetic graph and prior sensitivity (627 s measured)

Items (3): 1 table, Table S36 (`tab:scorecardsyn`); 1 table half, Table S49 (`tab:q3prior`),
synthetic half; 1 set of numbers in the text (the prior-sensitivity paragraph of Appendix E, 2
cells).

```sh
cd scorecard
python -I scorecard.py playground                   # B1: seeds 0..19; B3: seeds 0..9; out/pg_*.json; 267 s
python -I analyze_scorecard.py                      # tables.md, snippet_scorecard.tex, results_scorecard.json; 2 s; see the note
cd ../core
for P in 0.9 0.7 0.5; do Q3S_CONFIGS=prior Q3S_PRIOR=$P Q3S_OUT=q3_prior_raw_$P.json python -I q3_strict.py playground; done   # seeds 0..9; 90 s, 90 s, 109 s
Q3S_CONFIGS=thompson Q3S_TS_PRIOR=beta11 Q3S_OUT=q3_prior_raw_beta11.json python -I q3_strict.py playground                    # seeds 0..9; 69 s
python -I ../referral/q3_r4_analyze.py summarize out/q3_prior_summary.json out/q3_prior_raw_0.9.json out/q3_prior_raw_0.5.json out/q3_prior_raw_0.7.json out/q3_prior_raw_beta11.json   # under 1 s
```

| output | paper cells | status |
|---|---|---|
| `scorecard/out/pg_b1_main_core_seedNN.json`, `pg_b1_main_transport_seedNN.json` | Table S36 (`tab:scorecardsyn`), B1 columns: AUC logged = mean `log_auc_score`; AUC gain = mean `log_nested_delta` with interval; AUC under uniform exposure = mean `uni_auc_per_intent`. Definitions as in `analyze_scorecard.py`. Mechanisms: `conserved`, `raw`, `tr_fixed`, `eigentrust`, `review`, `stake_rank` (core), `twohop`, `geometric` (transport) | bit-identical |
| `scorecard/out/pg_b3_core_seedNN.json`, `pg_b3_transport_seedNN.json` | Table S36 (`tab:scorecardsyn`), B3 columns: shortlisted = number of seeds with `shortlisted` true; newcomer regret share = mean over seeds of `nc_attr` over `regret` | bit-identical (with the B1 columns: 60 files, 39 cells; the "baseline" cell is not compared) |
| `core/out/q3_prior_summary.json`, world `playground` | Table S49 (`tab:q3prior`), synthetic half (top 20, share, quality per policy and prior; 21 cells); Appendix E text (10 of 10; 10, 9 and 7 of 10) | bit-identical for the four raw files and for every printed cell. In the summary file 24 interval ends, none of them printed in the paper, differ from the stored ones; see the notes |

Note: `analyze_scorecard.py` ran on the synthetic outputs alone and wrote its tables;
`snippet_scorecard.tex` holds the rows as printed. Its cross-check block reports missing files
unless `core/out/raw_dyn_playground_main.json` (group B) and `core/out/raw_q3_strict.json` (group
C) are present. Those cross-checks are not needed for Table S36 (`tab:scorecardsyn`).

### Group F. Cohort feedback: regret against reconstruction (about 16 minutes, stored runtime)

Items (2): 1 table, Table S17 (`tab:leak`); 1 set of statements in the text (identifiability by
differencing, section 9 and Appendix C). No graph data.

```sh
cd cohort_feedback
python -I part3c_tradeoff.py 100                    # 20 seeds, one process; results_part3c_N100.json; 14 min (stored runtime 848 s)
python -I part3a_identifiability.py                 # 20 seeds; results_part3a_identifiability.json; about 2 min (estimate)
```

| output | paper cells | status |
|---|---|---|
| `cohort_feedback/results_part3c_N100.json`, key `results` | Table S17 (`tab:leak`): k = 5, D = 0, by refresh interval m and cohort family. The same file holds the runs with delays of 10 and 100 rounds behind the last sentence of the caption | equal at printed precision (earlier pass, full size, 20 seeds, Python 3.12.13 with numpy 2.5.1). Bit-for-bit equality not checked in either pass |
| `cohort_feedback/results_part3a_identifiability.json` | identifiability statements of section 9 and Appendix C | equal at printed precision (earlier pass, same environment). Bit-for-bit equality not checked in either pass |

`make_tables.py` in this directory also reads forest results and stops without them; compare the
JSON with `results/paper_tables/leak.csv` directly.

### Group G. k-distinct release rule and cohort families (about 16 minutes by stored runtimes, `sens.py` not timed)

Items (3): 2 tables, Table S22 (`tab:kdistinct`) and Table S44 (`tab:op3`); 1 figure,
Figure S5 (`fig:kdistinct`). No graph data. Needs a C compiler (`cc`); the link line is tested on
macOS only.

```sh
cd kdistinct
python -I kdistinct.py 100                          # 20 seeds; results_kdistinct_N100.json; stored runtime 572 s (244 s in the earlier pass)
python -I kdistinct.py 30                           # 20 seeds; results_kdistinct_N30.json; stored runtime 321 s
python -I sens.py                                   # results_sensitivity_design.json; runtime not recorded
python -I make_outputs.py                           # tables.md, snippet_kdistinct.tex, fig_regret_vs_thirdparty_top10.pdf
cd ../bandits
python -I exp4_op3_cohort_sim.py                    # 20 seeds; exp4_op3_cohort_sim.json; stored runtime 75 s
```

| output | paper cells | status |
|---|---|---|
| `kdistinct/results_kdistinct_N100.json` | Table S22 (`tab:kdistinct`): N = 100, k = 5, D = 0, by k_d and m. Format as `make_outputs.py` does: regret with no decimals, slope with 2, RMSE with 3 | equal at printed precision (earlier pass: all 180 cells equal to `results/paper_tables/kdistinct.csv`; unpinned numpy). Bit-for-bit equality not checked in either pass |
| `kdistinct/results_kdistinct_N30.json`, `results_sensitivity_design.json` | no cell of the paper; inputs of `make_outputs.py` | the two commands ran in the earlier pass; nothing in the paper to compare |
| `kdistinct/snippet_kdistinct.tex`, `tables.md`, `fig_regret_vs_thirdparty_top10.pdf` | Table S22 (`tab:kdistinct`) as printed; Figure S5 (`fig:kdistinct`) | not run in either pass: `make_outputs.py` stopped in the earlier pass for lack of matplotlib in that reader's environment and was not rerun. The points of the figure are the regret and top-tenth RMSE values of the table, which were compared (row above); the drawn figure was not regenerated |
| `bandits/exp4_op3_cohort_sim.json` | Table S44 (`tab:op3`): cohort families on 30 arms, regret of explore-then-commit, log-log slope | equal at printed precision (earlier pass, 20 seeds). Bit-for-bit equality not checked in either pass |

The simulators of groups F and G draw their random numbers from seeded generators; `kdistinct`
runs its core in C with BLAS, so equality to the printed precision, not bit for bit, is the claim
there.

### Group H. Fresh window and the retaining slot on the synthetic graph (about 25 minutes at 2 processes, estimate)

Items (1): 1 table half, Table S13 (`tab:freshwindow`), synthetic half: 8 rows, 48 cells, from 11
configurations, seeds 0..19, 200 rounds, 220 runs. Commands and options are those of
`freshwindow/README.md`.

```sh
cd freshwindow
REP_BENCH_WORLDS=playground NPROC=2 FW_TIERS=3 python -I freshwindow.py      # out/runs/*.json; about 25 min at 2 processes
REP_BENCH_WORLDS=playground python -I analyze_freshwindow.py                 # table_freshwindow.csv and four more files; 1 s
```

The runtime is an estimate: 22 of the 220 runs took 145 s at 2 processes; the per-run times stored
with the paper's runs sum to 6,979 s, so allow up to an hour on a loaded machine. The analysis is
standalone: it needs the outputs of `freshwindow.py` only, compares `table_freshwindow.csv` with
`../results/paper_tables/freshwindow.csv` cell by cell when the horizon is 200, and prints the
count and every difference.

| output | paper cells | status |
|---|---|---|
| `freshwindow/out/runs/*.json`; `freshwindow/table_freshwindow.csv` | Table S13 (`tab:freshwindow`), synthetic half, all 8 rows: shortlisted with Wilson 95% interval, median rounds, quality difference with bootstrap interval, at X = 5 and X = inf | equal at printed precision (earlier pass: 220 runs on Python 3.9.6 with numpy 2.0.2, below the stated minimum). Bit-for-bit equality not checked in either pass |
| the two commands exactly as written above | the same cells | not run in either pass as written. In the earlier pass `analyze_freshwindow.py` still required the outputs of groups C and D and stopped without them; the reader obtained the cells by calling the script's own functions from a driver. The script was made standalone afterwards |

Outside the two passes, `freshwindow/README.md` records two staging checks: the standalone analysis
run on the 220 stored synthetic runs behind the paper gives all 48 cells as printed, and
`freshwindow.py` rerun for seeds 0 and 1 (22 runs) is identical to the stored runs except for the
timing field. Seeds 2..19 were not rerun in that check.

<!-- group I and J: begin -->
### Group I. Public scorecard through the plug-in interface (about 57 minutes at 3 processes, scaled from a partial timing)

Items (4): Table S19 (`tab:scorecardpublic`), Table S37 (`tab:scorecardpublicb2`), Table S2 (`tab:limits`) and the
synthetic half of Table S40 (`tab:probe`). The scorecard
through the plug-in interface (`plugin/`): every registered mechanism (13) and one control, the
black-box attacker of `plugin/attacker.py`, the three questions, on the synthetic graph, seeds
0..19. Every number is SYNTHETIC. The paper's other attack tables (groups A and E, and the forest
tables) come from the hand-written attackers and are not touched by this group. The same script
with `forest --data-dir DIR` gives Table S38 (`tab:scorecardforestbb`) and
Table S39 (`tab:scorecardforestbbb2`) (section 3.1).

Pass: none yet. The interface was added after both reproduction passes, and the numbers below are
those of the rerun made after two rounds of repairs. First round: the information barrier (view
indices permuted, one representation of spawned sub-agents, one log format), the attack world
(honest newcomers arrive with the rings; the control mechanism), and the attacker's goal (rank 3,
5, 10 and 20 are all run). Second round, after an audit: the four goals are paired (within a seed
every goal attacks the same five intents; four sets of eight rings per seed), the interval of the
best goal takes the choice of the goal inside the bootstrap, the attacker can mimic the honest
stake convention and can enter late by wash, a registration and a wash interaction carry the same
stamp, and the attacker's queries run in a forked child process. A third round (A16) tried to route the live round and the
attacker through one entry point and to hide the seed; an audit found the seed still recoverable
and the entry point not result-neutral, and both were reverted. The package as shipped reproduces
the second round: a 2-seed run gave 84 of 84 per-seed files identical to the stored ones (timing
and evaluation counts excluded). The numbers differ from
those of the earlier runs of this group, which are no longer reproduced by the package.

`limits_synthetic.sh` prints, per rule of `plugin/limits.py`, the ring variants of 16 never
selected through the ranking and the share of honest newcomers' rounds not listed (expected,
as shipped: control (random half) 5, 51%; rule 1: 16, 0%; rule 2: 15, 0%; rule 2b: 16, 0% (review
score), 2, 0% (standing); rules 3 (three forms), 4, 5, 6, 7: 16, 0%; rule 8: 9, 0% (hub alone 4);
rule 9: 16, 32%; rule 10: 1, 0%; plain standing 1, 0%; review score 0, 0%). `probe_synthetic.sh` writes the synthetic rows and the single rules
of `tab:probe`; the forest rows need `python -I plugin/probe_table.py forest --data-dir D`.

```sh
python -I tests/test_plugin.py                 # 10 tests; 642 s with one other job running; prints "10 of 10 tests passed"
sh scripts/limits_synthetic.sh                # tab:limits: the audit's rules (plugin/limits.py), 16 ring variants, 2 seeds, one process; 24 minutes with one other job running
sh scripts/probe_synthetic.sh                 # tab:probe, synthetic half: 60 views, one process; 9 minutes with two other jobs running; plugin/out/snippet_probe.tex
NPROC=3 sh scripts/scorecard_synthetic.sh      # 14 names x 20 seeds x (B1, B2, B3); about 57 minutes at 3 processes (scaled from 11.5 of the 20 seeds, which took 33 minutes; the script's default is NPROC=2)
NPROC=3 VAL_SEEDS=20 python -I plugin/validate_blackbox.py playground    # black-box against hand-written attackers; about 9 minutes at 3 processes when last timed (before the second round of repairs)
```

The scorecard script may be run from anywhere and resumes: finished per-seed files in `plugin/out/`
are reused. `SC_SEEDS=2 SC_HORIZON=20 sh scripts/scorecard_synthetic.sh` is a short run
(about 8 minutes at 2 processes, measured). B2 runs four sets of eight rings per mechanism and
seed, and for some mechanisms each set twice (a second attacker variant), every run in a child
process of its own, so B2 is the longest part. The attacker's queries need `os.fork` to be
isolated from the live mechanism; on a platform without it they run on a deep copy in the same
process (same numbers for the registered mechanisms).

| output | content | expected |
|---|---|---|
| `plugin/out/playground_<mechanism>_<b1,b2,b3>_seedNN.json` | 840 files: per name, part and seed; aggregates, per-ring selection counts and the aggregates over honest newcomers | deterministic given the seed (the test `test_determinism` checks two parts); timing fields differ |
| `plugin/out/results_scorecard_playground.json` | every number of the two tables with its interval, the 16 ring variants, r* per goal and by intent size, the share of resamples in which each goal is the best, the honest newcomers, the attacker's evaluation counts | first table below |
| `plugin/out/scorecard_playground.csv`, `scorecard_playground.md` | one row per name | 14 rows; first table below |
| `plugin/out/snippet_scorecard_public.tex` | two LaTeX tables (booktabs): headline numbers, and B2 in detail | a subset of the columns of the CSV |
| `plugin/out_validate/results_validate_playground.json`, `tables_validate_playground.md` | ratio black-box over hand-written per mechanism | not rerun after the second round of repairs; on seeds 0 to 2 the black-box runs of the validation are identical before and after it. Expected as before: standing, hub ring of ten at rank 3: r* ratio 1.00 [0.94, 1.07] at tau = 2; review score and ranking by stake 1.00 with the hand-written attacker's instruments; each attacker at the goal with its lower r*: standing 1.15 [0.99, 1.37], review score 1.00 [1.00, 1.00], clique ring with wash allowed 1.01 [0.42, 2.62] |

Expected headline numbers (mean and 95% interval; B1 and B2 bootstrap over seeds, B3 Wilson). The
B2 column is the lowest r* over the four goals of the hub ring of ten; its interval resamples
seeds and takes the lowest goal inside every resample. "Best goal" names the goal only if it is
the lowest in at least 95% of the resamples ("not clear" otherwise; "any": the attack is free or
the ring is never selected, at every goal). "never": no seed with a selection of the ring through
the ranking; "0": a selection in at least one seed, at no cost. "Not listed" is the share of
rounds in which the honest newcomers of the attack world are not eligible (not admitted, or a
score of zero); it does not measure whether they are served.

| mechanism | B1: AUC, uniform exposure | AUC gain, logged outcomes | B2: r* at p=0.1, tau=2, hub ring of 10, best of four goals (interval with the choice of goal resampled) | best goal (rank), if clear | B2: honest newcomers not listed (share of newcomer-rounds) | B3: seeds shortlisting a better newcomer | newcomer share of regret |
|---|---|---|---|---|---|---|---|
| standing, conserved transport | 0.502 [0.501, 0.502] | -0.001 [-0.003, 0.002] | 0.22 [0.18, 0.25] | 20 | 0% | 0/20 [0.00, 0.16] | 0.100 [0.093, 0.106] |
| standing, two-hop cut | 0.502 [0.501, 0.502] | -0.001 [-0.003, 0.001] | 0.22 [0.19, 0.25] | 20 | 0% | 1/20 [0.01, 0.24] | 0.100 [0.094, 0.105] |
| standing, geometric inheritance | 0.501 [0.501, 0.502] | -0.002 [-0.004, 0.000] | 0.01 [0.01, 0.01] | not clear | 0% | 0/20 [0.00, 0.16] | 0.100 [0.093, 0.105] |
| raw PageRank | 0.503 [0.502, 0.503] | 0.000 [0.000, 0.000] | 0 | any | 0% | 0/20 [0.00, 0.16] | 0.100 [0.092, 0.106] |
| TrustRank, fixed trusted set | 0.502 [0.501, 0.503] | +0.003 [0.002, 0.004] | 0 | any | 0% | 0/20 [0.00, 0.16] | 0.099 [0.092, 0.104] |
| TrustRank, seeds: mass >= 1 | 0.502 [0.502, 0.503] | -0.001 [-0.002, 0.000] | 0.33 [0.27, 0.37] | not clear | 0% | 1/20 [0.01, 0.24] | 0.098 [0.092, 0.103] |
| TrustRank, seeds: mass >= 2 | 0.502 [0.501, 0.502] | +0.002 [0.001, 0.003] | 0.14 [0.13, 0.15] | not clear | 0% | 0/20 [0.00, 0.16] | 0.100 [0.095, 0.105] |
| EigenTrust, fixed trusted set | 0.502 [0.501, 0.503] | +0.001 [0.000, 0.002] | 0 | any | 0% | 0/20 [0.00, 0.16] | 0.099 [0.093, 0.104] |
| SybilRank filter, then standing | 0.500 [0.500, 0.501] | 0.000 [-0.001, 0.001] | 2.00 [1.73, 2.26] | not clear | 25% | 0/20 [0.00, 0.16] | 0.099 [0.092, 0.105] |
| review score | 0.525 [0.525, 0.526] | +0.018 [0.016, 0.021] | 0.16 [0.15, 0.16] | 20 | 0% | 18/20 [0.70, 0.97] | 0.081 [0.074, 0.086] |
| Beta reputation, half-life 20 rounds | 0.525 [0.525, 0.526] | +0.012 [0.009, 0.015] | 0.13 [0.13, 0.13] | 20 | 0% | 19/20 [0.76, 0.99] | 0.069 [0.062, 0.075] |
| stake of 10c, rank by standing | 0.502 [0.501, 0.502] | -0.001 [-0.003, 0.002] | 0.73 [0.69, 0.77] | 10 | 0% | 0/20 [0.00, 0.16] | 0.100 [0.093, 0.106] |
| rank by stake | 0.499 [0.498, 0.499] | 0.000 [-0.001, 0.000] | 0.75 [0.72, 0.77] | 20 | 0% | 0/20 [0.00, 0.16] | 0.097 [0.091, 0.102] |
| control: incumbents only | 0.502 [0.501, 0.502] | -0.001 [-0.003, 0.002] | never | any | 100% | 0/20 [0.00, 0.16] | 0.100 [0.093, 0.106] |

Comparison file: `results/paper_tables/scorecardpublic.csv` and `scorecardpublicb2.csv` hold the
two tables as printed in the paper build of 2026-11-12, which shows the run of this group after
the repairs (honest newcomers, four paired goals, 14 rows); the same holds for
`scorecardforestbb.csv` and `scorecardforestbbb2.csv`.

Status: run once by the authors, on the machine and versions named in section 0 (Python 3.14.6,
numpy 2.5.4, scipy 1.18.1, macOS on Apple silicon), after the repairs. Not part of either
reproduction pass. Bit-for-bit equality of a second run was checked by the determinism test only,
not for the full seed set. What the authors checked themselves: with the index permutation switched
off and no honest newcomers, the harness reproduces the per-ring selection counts of the first run
of this group for standing, the review score, ranking by stake, raw PageRank and the fixed trusted
set (seed 0); with the permutation on, the scores computed element by element (review score, rank
by stake) stay identical, and the graph scores differ in individual selections, because the sums
of the fixed point are taken in another order. The B1 and B3 runs equal those of
`scorecard/scorecard.py` for eight mechanisms (seed 0; B1 to 1e-16, B3 exactly).

### Group J. Repairs of the spectral learners and subsample-then-explore baselines (about 13 minutes at 3 processes, measured)

Items (1): 1 table half, Table S14 (`tab:spectralmanyarm`), synthetic half: 15 rows, 45 cells, from
15 configurations, seeds 0..9, 200 rounds, 150 runs. Commands and options are those of
`manyarm/README.md`. Every number is SYNTHETIC.

```sh
cd manyarm
NPROC=3 python -I manyarm.py playground        # out/runs/*.json; tiers 2, 12, 14, 20; about 13 minutes at 3 processes
python -I analyze_manyarm.py                   # results_spectral_manyarm.json, tables, snippet; compares with the paper's cells; 1 s
```

| output | paper cells | status |
|---|---|---|
| `manyarm/out/runs/playground_<seed>_<configuration>.json`; `manyarm/tables_spectral_manyarm.md` | Table S14 (`tab:spectralmanyarm`), synthetic half: shortlisted with Wilson 95% interval, median rounds, quality minus standing alone | none yet (added after both passes). Checked by the authors: the comparison of `analyze_manyarm.py` with `results/paper_tables/spectralmanyarm.csv` gave 54 cells compared, 0 different; the 100 run files of the configurations made for the table were compared leaf by leaf with the stored runs behind the paper, timing fields excluded: 100 identical; the 50 reference runs were compared with the stored runs of group C: 50 equal (integers exactly, sums to a relative 2e-16) |

The forest half of the table needs the private data (section 3.2) and was not run from this
package.
<!-- group I and J: end -->

## 3. Not regenerable from this package

Every row of section 1 that is not "yes" is here, with its reason. No forest-world simulation was
run from this package in either pass. The forest tables of the plug-in scorecard,
Table S38 (`tab:scorecardforestbb`) and Table S39 (`tab:scorecardforestbbb2`), were produced by the
authors with `plugin/scorecard_public.py forest`; that is not a pass.

### 3.1 Needs the private forest (script included)

These need the REP Web invite forest, which is available under a data use agreement only (see
`README.md`). With the data, pass `--data-dir`. Not run in either pass.

| paper item | script |
|---|---|
| Table S7 (`tab:q1sim`), Table S42 (`tab:sweep`), Table S48 (`tab:q1sens`) | `core/q1_static.py`, `core/analyze.py`, `core/edge_price_q1.py`, `referral/d_dollar.py`, `core/spawn_demo.py` |
| Table S46 (`tab:q1ref`) | `referral/q1_referral.py` |
| Table S47 (`tab:q1base`) | `baselines/q1_baselines.py`, `baselines/sybilrank_batches.py` |
| Table S43 (`tab:q4dis`) | `core/dyn.py q4`, `core/analyze.py q4`, `core/q4_boundary.py` |
| Table S8 (`tab:profitref`), Table S9 (`tab:rstar`) top rows, Table S26 (`tab:profitmech`), Table S45 (`tab:profitsens`), Figure S3 (`fig:breakeven`), Figure S7 (`fig:profitsurf`) | `attack_profit/sim_profit.py forest`, `analyze_profit.py`, `make_snippet.py`, `figs_profit.py` |
| Table S10 (`tab:reentrymain`), Table S28 (`tab:reentry`), Table S29 (`tab:reentrycstar`) | `reentry/sim_reentry.py`, `analyze_reentry.py`, `make_snippet.py` |
| Table S30 (`tab:profitratio`), Table S31 (`tab:milksel`), Table S32 (`tab:milkprofit`), and the bottom rows of Table S9 (`tab:rstar`) | `milk/sim_milk.py`, `analyze_milk.py`, `analyze_xc.py`, `make_snippet.py` |
| Table S18 (`tab:scorecard`), Table S33 (`tab:scorecardb2`), Table S34 (`tab:scorecardb13`), Table S35 (`tab:scorecardsens`) | `scorecard/scorecard.py forest`, `scorecard/analyze_scorecard.py` (B2 columns from `attack_profit/`) |
| Table S38 (`tab:scorecardforestbb`), Table S39 (`tab:scorecardforestbbb2`) | `plugin/scorecard_public.py forest --data-dir DIR --out DIR` (the plug-in scorecard with the black-box attacker; `SC_SEEDS=20 SC_SEEDS_B3=10`) |
| Table S15 (`tab:smoothness`) | `cohort_feedback/part1_smoothness.py` (also needs `--aux-dir`), `bandits/exp1_smoothness.py` |
| Table S16 (`tab:effstruct`) | `cohort_feedback/part2_effdim.py` (the hypothetical graphs are built on the nodes of the real tree) |
| Table S21 (`tab:replay2`) | `referral/c2_instance.py`, `bandits/exp2_bandits.py`, `bandits/exp2_controls.py` |

### 3.2 Forest halves and panels of the items marked "part"

Same reason: the script is included and needs the private forest. Not run in either pass.

| paper item | script |
|---|---|
| Figure S1 (`fig:q1sim`), panels (a), (b) | the scripts of Table S7 (`tab:q1sim`) above |
| Figure S2 (`fig:q4sim`), panel (a) | the scripts of Table S43 (`tab:q4dis`) above |
| Table S11 (`tab:q3`) and Table S49 (`tab:q3prior`), forest halves; Figure S8 (`fig:q3`), panels (A), (C) | `core/q3_strict.py forest`, `core/analyze_q3_strict.py`, `referral/run_q3_r4.sh` |
| Table S12 (`tab:lockin`) and Table S25 (`tab:sellabels`), forest halves; Figure S4 (`fig:headstart`), left column; Figure S6 (`fig:discovery`), top row | `lockin/lockin.py forest`, `lockin/analyze_lockin.py` |
| Table S13 (`tab:freshwindow`), forest half | `freshwindow/freshwindow.py` (tiers 1, 2, 4 to 11), `freshwindow/analyze_freshwindow.py` |
| Table S14 (`tab:spectralmanyarm`), forest half | `manyarm/manyarm.py forest` (tiers 1, 10, 11, 13, 15, 16, 21, 22), `manyarm/analyze_manyarm.py` |

### 3.3 Script not included

- Table S20 (`tab:smoothness-control`), the planted-rate power control of the smoothness test.
  Reason: its script is not included. It uses the real graph with synthetic labels, so it would
  need the private forest as well.
- Table S50 (`tab:effdim`), the kernel effective dimension. Reason: its script is not included; it
  depends on a module of the private analysis repository. It needs the private forest as well.
- Table S4 (`tab:outcomes`), Table S5 (`tab:r1`), Table S6 (`tab:quality`),
  Table S24 (`tab:qualityfc`) and Figure S9 (`fig:r1`): the real-data analyses of Section 5 (which outcomes
  the export carries, who invites, behavioural proxies, the forward-chaining design of Appendix
  D.4). Reason: they are analyses of the real data, not simulations, and their scripts are not
  included in this package. The real-data analysis scripts of Section 5 are provided together with
  the forest under the data use agreement.
- Table S23 (`tab:verifier`), the verifier frontier on real inviters (section 6.1 and Appendix
  D.1). Reason: a real-data analysis; its script is not included, and it needs the private forest.
- Figure S10 (`fig:credit`), the closed form of Lemma 3.6. Reason: the script that draws it is not
  included. It needs no data: the formula is in the paper, and `core/common.py` (`rule_mult`,
  `spawn_honest`) implements the transport rules it describes.

### 3.4 Descriptive

Table S1 (`tab:protocol`), Table S3 (`tab:provenance`) and Table S41 (`tab:card`) are descriptive.
Reason: nothing is computed, so there is nothing to regenerate.

### 3.5 Files that differ from the paper's even for public items

- The paper's figure files: drawn by a script of the paper repository from the result files named
  in section 2. The figure scripts of the package (`lockin/analyze_lockin.py`,
  `core/analyze_q3_strict.py`, `kdistinct/make_outputs.py`, `freshwindow/analyze_freshwindow.py`,
  `attack_profit/figs_profit.py`) draw figures with the same content, not the same files.
- LaTeX snippets for some public tables: `attack_profit/make_snippet.py` reads the forest results
  when it is imported, so it cannot be run without them; its function `table_ref` gives the rows of
  Table S27 (`tab:profitrefsyn`) when called on `results_profit_playground.json`.
  `cohort_feedback/make_tables.py` and `bandits/make_tables.py` read forest result files as well.
  For those items compare the JSON outputs with `results/paper_tables/*.csv`.
