# rep-bench

Simulation harness and benchmark graph for [Liquid Reputation for a World of Agents: Newcomer Exploration, Revocation, and the Cost of Re-entry](https://replabs.si/research/liquid-reputation)
by Max Choly, Denis Dubynin, Michal Valko, Carina Sadova, Vasily Sumanov.

Table, figure and section numbers in this directory follow the build of 12 November 2026. The LaTeX label
next to each number identifies the item in the current technical report.

The benchmark asks three questions in one simulation loop.

- **B1. Does standing predict later outcomes?** We use information available at the cutoff to
  predict what happens next. In simulation, we measure AUC for interaction success.
  REP Web records provide proxies such as a new connection.
- **B2. Does an attack pay?** We estimate expected profit after the cost of acquiring standing
  and find where the attacker breaks even as detection probability and revocation delay vary.
- **B3. How quickly does a better newcomer reach the shortlist?** We count rounds until a newcomer
  better than every incumbent ranks in the top 20 by standing. We track selection, service
  (at least one successful deal) and the effect of exploration on matching quality separately.

Section 9 of the paper adds an open direction: exposure as a bandit on a graph when outcomes are
released only as delayed cohort averages over at least k agents. The cohort-feedback simulators
for it are in `cohort_feedback/`, `kdistinct/` and `bandits/`.

What is public here and what is not:

| | in this package |
|---|---|
| the harness (all code) | yes, Apache 2.0 |
| the synthetic graph (10,000 accounts; one set by hand to an author's attested profile, with consent, as levels only) | yes, `data/synthetic/`, CC BY 4.0 |
| aggregate result tables of the paper | yes, `results/paper_tables/`, CC BY 4.0 |
| the REP Web invite forest (pseudonymized real data) | no; shared under a data use agreement only, and only once a legal review of the basis for sharing is complete |

Every number is labelled REAL DATA, SIMULATION SEEDED BY REAL DATA, or SYNTHETIC. Read
`CLAIMS-AND-LIMITATIONS.md` before quoting anything.

## Install

Python 3.12 or later is the stated minimum (`requirements.txt`). The paper's runs, and the
bit-for-bit reproduction of the stored outputs reported in `REPRODUCE.md`, were made on Python
3.14.6 with the pinned versions of `requirements.txt`, on macOS (Apple silicon), for groups A to E. On any other
interpreter, platform or library version the claim is equality at the precision printed in the
paper, not bit-for-bit equality.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

There is nothing to build. Each directory is a set of scripts that put `core/` on the import path
themselves; run a script from inside its own directory unless stated otherwise.

## Public data: B1 on Bitcoin OTC and Alpha

`public_b1/` reruns the paper's pre-specified B1 test on two public signed rating networks; the plan is
the amendment of 24 November 2026 in [PROTOCOL.md](PROTOCOL.md), and the steps are in
[public_b1/README.md](public_b1/README.md).

## Quick start (synthetic world, no private data)

The synthetic world is called `playground` on the command line. These commands were run from a
clean copy of this package with the private data unreachable; times are wall-clock on a laptop,
2 processes.

```sh
# B2: attack profit under every built-in mechanism, 2 seeds (29 s), then the analysis (3 s)
cd attack_profit && NPROC=2 A2_SEEDS=2 python -I sim_profit.py playground && python -I analyze_profit.py

# B3: newcomers, lock-in and the price of exploration, 2 seeds, 50 rounds (33 s), then tables and figures (2 s)
cd lockin && NPROC=2 LOCK_PARTS=A LOCK_SEEDS=2 LOCK_HORIZON=50 python -I lockin.py playground \
  && LOCK_SEEDS=2 LOCK_HORIZON=50 LOCK_PARTS=A python -I analyze_lockin.py

# Section 9: cohort-feedback simulators, small and short
cd bandits && COHORT_SEEDS=3 python -I exp4_op3_cohort_sim.py               # 14 s
cd cohort_feedback && COHORT_SEEDS=3 python -I part3c_tradeoff.py 30 quick  # 19 s
cd kdistinct && python -I kdistinct.py 30 quick                             # 16 s, compiles kd.c with cc

# add your own mechanism through the plug-in interface and get its benchmark numbers (148 s)
python -I examples/add_mechanism.py

# tests of the plug-in interface: information barrier, probe, registry, determinism, end to end, side channel, stake convention, late entry (about 2 minutes)
python -I tests/test_plugin.py

# public scorecard: 13 mechanisms and one control, black-box attacker, B1 to B3, 20 seeds (about 57 minutes at 3 processes; REPRODUCE.md, group I)
sh scripts/scorecard_synthetic.sh

# repairs of the spectral learners and subsample-then-explore baselines, synthetic half (about 13 minutes at 3 processes; REPRODUCE.md, group J)
cd manyarm && NPROC=3 python -I manyarm.py playground && python -I analyze_manyarm.py
```

`scripts/quick_synthetic.sh` runs the first six in order. Full reproduction of the paper's
synthetic-world and simulator tables: `REPRODUCE.md`.

## The interface

A mechanism is a function from attested facts, a graph and time to a score per provider, plus an
optional admission rule. The harness runs every mechanism in the same loop: each round, requesters
draw an intent, take the 20 best providers that claim it under the mechanism's score, and choose
among them in proportion to the score; outcomes are drawn from true quality and written back to the
graph and to the record.

In code, a mechanism is one class (`plugin/api.py`):

```python
class Mechanism:
    purchasables = None                 # optional: Purchasables(facts, stake, wash), the attacker's menu
    def reset(self, view, seed): ...    # optional: once, before round 0 (choose a trusted set)
    def score(self, view, intent): ...  # required: nonnegative score per identity
    def admit(self, view, intent): ...  # optional: boolean mask, False = never listed
```

The mechanism is never handed the simulator. Each round it gets a `View`, a read-only copy of what
a deployed mechanism could observe:

| input | where |
|---|---|
| attested facts | `view.facts` (seed mass of the facts each identity attested), `view.claims` (intents declared), `view.stakes`, `view.delegation` (who spawned whom, generation, count, share), `view.multiplicity` |
| graph | `view.adjacency()`: sparse weighted adjacency over present identities (invites, delegation, vouches, attested interactions); `view.edges()`; `view.present`, `view.provider`, `view.principal` |
| logged outcomes | `view.provider_counts()` (count and successes per provider), `view.pair_counts()` (per requester and provider), `view.log()` (with the round of each interaction) |
| time | `view.round`, `view.arrived` (the round in which each identity registered) |
| not in the view | true quality, skill, fit, tastes, ring membership, any attacker flag |

`tests/test_plugin.py` checks the barrier in two ways. First by reference: a mechanism that tries
to reach ground truth through the view fails, no array of a view shares memory with the
simulator's ground truth, the simulator is not reachable from a view or from a mechanism by any
chain of references, and views are read-only. Second by a probe (`plugin/probe.py`): a classifier
that receives only the view tries to pick out the ring identities from how the simulator stores
an identity (its index, its delegation rows, its flags, its round of arrival, the stamps of its
log rows), and must do no better than chance. For that, the indices of all identities that register after reset are
permuted per seed, honest and ring identities carry their spawned sub-agents in the same form, and
in the attack world as many honest newcomers arrive as ring identities, in the same round. What a
deployed mechanism could observe (facts, edges, stakes, logged outcomes, the round of arrival) is
in the view and does separate a ring; that is the subject of the benchmark, not a leak.
The barrier works inside one Python process and is not a sandbox; `plugin/README.md` states what
it guarantees and what it does not.

### Add a mechanism: minimal worked example

`examples/add_mechanism.py` (runs as is, synthetic world, 148 s):

```python
import numpy as np
from plugin import Mechanism, Purchasables, register
from plugin.bench import benchmark, headline

@register("in_degree", label="in-degree (toy)")
class InDegree(Mechanism):
    """Score: total edge weight pointing at the identity. No admission rule."""
    purchasables = Purchasables(facts=False, stake=None, wash=True)
    def score(self, view, intent):
        return np.asarray(view.adjacency().sum(0)).ravel()

row = benchmark("in_degree", kind="playground", seeds=3)   # B1, B2 and B3 on the synthetic graph
print(headline(row))                                       # the headline numbers, with intervals
```

Registration is the decorator; no list in the package is edited. `benchmark` runs the three
questions with the black-box attacker and returns the scorecard row of the mechanism;
`plugin/scorecard_public.py` does the same for every registered name.

### The black-box attacker

`plugin/attacker.py`. One attacker for every mechanism. It sees the view, knows which identities
are its own, and queries `score` and `admit` on its own copy of the mechanism, on hypothetical
views that add its candidate fact purchases, stakes and wash interactions. It looks for the
least-cost plan that puts the ring's best member strictly above the honest provider at a given
rank (falling back to rank 5, 10, 20), for hub and clique rings of M identities with g attack
edges. The goal is an input: the scorecard runs the hub ring of ten at the goals rank 3, 5, 10 and
20, every goal on the same five intents within a seed, and reports, per mechanism, the lowest
observed break-even ratio over the four alongside the fixed goals. The scorecard repeats
the choice in each bootstrap resample. The attacker's queries run in a forked child process,
so that a mechanism learns nothing from being queried.

- Search: probes that drop instruments the mechanism does not respond to; then, one instrument at
  a time, bisection on the wash count and on the stake, and for facts the plans "bundle a for the
  best member, bundle b for n supporters" with bisection on n and pruning by the best cost so far,
  followed by single-step downgrades. No linearity is assumed. Bisection assumes that buying more
  never hurts; violations among the evaluated plans are counted and reported.
- Budget: at most 200 mechanism evaluations per search: one search per ring and goal at entry, a
  second one where holding an honest provider's stake changes what the mechanism returns, and one
  per ring and round where wash is topped up. The numbers used are stored per ring (`bb.evals`,
  `bb.mimic.evals`, `bb.evals_maintain`).
- Failure mode: it can overpay. The cost it reports is an upper bound on the least cost, so the
  break-even ratio r* it gives is an upper bound, and a mechanism can look harder to attack than it
  is. `CLAIMS-AND-LIMITATIONS.md` gives the measured gap to the hand-written attackers
  (`plugin/validate_blackbox.py`).

### What remains hand-written

- **Every attack number of the paper except the plug-in scorecards.** The tables with labels
  `tab:scorecardpublic`, `tab:scorecardpublicb2`, `tab:scorecardforestbb` and
  `tab:scorecardforestbbb2` come from the black-box attacker through the interface. Every other
  attack number comes from the hand-written, mechanism-specific attackers (`MSim.buy()` and
  `_wash()` in `attack_profit/sim_profit.py`, and `reentry/`, `milk/`) and from the simulator
  classes `MSim`, `B1Sim`, `B3Sim`. Those scripts are unchanged and regenerate the same outputs.
- **The ring.** Hub and clique topologies, their size and the number of attack edges are given to
  the attacker, not searched.
- **The attacker's goal.** The target rank is an input. The scorecard picks the goal with the
  lowest observed break-even ratio and requires at least 95% of bootstrap resamples
  to agree before naming it.
- **Re-entry, identities bound to persons, build-then-milk** (`reentry/`, `milk/`) and the
  **exploration policies** of the newcomer designs are written against the simulator classes and
  have not been ported to the interface.
- **Prices.** The fact bundles and the price of a wash interaction are parameters of the harness
  (`plugin.harness.Market`); the price of a stake is declared by the mechanism.

## Layout

| directory | what | worlds |
|---|---|---|
| `core/` | simulation core: operator and transport rules (`common.py`), the two worlds (`worlds.py`), the agent loop (`sim.py`), least-cost acquisition (`q1_static.py`), B1 and matching (`dyn.py`), exploration policies and newcomers (`q3_exposure.py`, `q3_regret.py`, `q3_strict.py`), break-even check (`q4_boundary.py`), analysis (`analyze*.py`), `run_all.py`, model description (`MODEL.md`) | both |
| `attack_profit/` | mechanisms in one loop (standing under fanout-normalized delegation, raw PageRank, TrustRank with a fixed set and with open seed rules, EigenTrust, SybilRank filter, review score, stake and slash, rank by stake); hub and clique rings; expected attack profit | both |
| `reentry/` | detection, revocation and re-entry inside the loop; identities bound to persons (finite supply) | forest |
| `milk/` | build-then-milk attacker; Beta reputation with decay | forest |
| `baselines/` | trusted-seed baselines for acquisition cost; SybilRank on the real forest | both / forest |
| `referral/` | referral-tree baselines for the transport rule; price sensitivity; spectral diagnostics | forest (mostly) |
| `lockin/` | feedback loop: lock-in, selective labels, head-start randomisation, delayed feedback | both |
| `freshwindow/` | newcomer discovery against the length of the fresh window, and a reserved slot that also admits top performers (the paper's Table `freshwindow`) | both |
| `manyarm/` | repairs of the spectral learners (a larger basis, newcomer indicators, a coordinate for fresh providers) and subsample-then-explore baselines in the newcomer design (the paper's Table `spectralmanyarm`) | both |
| `scorecard/` | one scorecard across mechanisms for B1 and B3 | both |
| `plugin/` | the plug-in interface: mechanism API and registry, restricted view, black-box attacker, the mechanisms as adapters and one control, the public scorecard (B1, B2, B3 for every registered name), validation against the hand-written attackers, the probe of the information barrier | both |
| `tests/` | tests of the plug-in interface (offline, synthetic) | synthetic |
| `bandits/` | simulated bandits on the real graph; cohort-only feedback simulator (`exp4_op3_cohort_sim.py`, synthetic) | forest / synthetic |
| `cohort_feedback/` | smoothness and effective dimension on the forest; identifiability by differencing and the regret against reconstruction trade-off under cohort releases (synthetic) | forest / synthetic |
| `kdistinct/` | cohort release rule with k distinct agents per publication (synthetic, C core) | synthetic |
| `data/synthetic/` | the synthetic graph (`graph_export.public.json`), see `DATASHEET.md` | |
| `configs/` | fixed seeds, grids and the published calibration | |
| `results/paper_tables/` | the paper's result tables as CSV, with `INDEX.csv` | |
| `examples/`, `scripts/` | worked example; quick runs | synthetic |

Each directory has its own `README.md` with its commands.

Where the pieces named in the paper live:

- Transport rules: `core/common.py` (`rule_mult`, `spawn_honest`); rule `a` is unconserved minting,
  `b` fanout-normalized delegation (key `conserved`, its earlier name), `c` the two-hop cut. Referral-tree variants: `referral/q1_referral.py`.
- Mechanisms: `plugin/mechanisms.py` (all of them on the plug-in interface); the versions behind the
  paper's tables are `attack_profit/sim_profit.py` (`MSim.scores`), `milk/sim_milk.py` (Beta
  reputation) and `baselines/q1_baselines.py` (static versions of TrustRank and EigenTrust).
- Attackers: black-box, for any mechanism (`plugin/attacker.py`); hand-written, behind the paper's
  tables: least-cost purchase (`core/q1_static.py`, `MSim.plan`, `MSim.buy`), hub and clique
  rings (`MSim.add_ring`), re-entry and identities bound to persons (`reentry/sim_reentry.py`),
  build-then-milk (`milk/sim_milk.py`).
- Exploration policies: `core/q3_exposure.py`, `core/q3_strict.py` (epsilon, reserved slot, Thompson
  sampling, UCB, spectral UCB and spectral Thompson sampling, capacity-capped oracle).
- Cohort-feedback simulators: `bandits/exp4_op3_cohort_sim.py`, `cohort_feedback/part3a_identifiability.py`,
  `cohort_feedback/part3c_tradeoff.py`, `kdistinct/kdistinct.py`.

## Which script regenerates which table

Table labels are the LaTeX labels of the paper; `results/paper_tables/INDEX.csv` gives the table
number and caption for each. "Forest" rows need the private data (next section).

| paper table (label) | scripts | world |
|---|---|---|
| `q1sim`, `sweep`, `q1sens` (acquisition cost, price sweeps) | `core/q1_static.py`, `core/analyze.py`, `core/edge_price_q1.py`, `referral/d_dollar.py` | forest |
| `q1ref` (referral-tree baselines) | `referral/q1_referral.py` | forest |
| `q1base` (trusted-seed baselines) | `baselines/q1_baselines.py` | forest |
| `q4dis` (cells where closed form and simulation differ in sign) | `core/dyn.py q4`, `core/q4_boundary.py` | forest |
| `profitref`, `profitmech`, `profitsens`, `rstar` (attack profit across mechanisms) | `attack_profit/sim_profit.py`, `analyze_profit.py`, `make_snippet.py` | forest |
| `profitrefsyn` | the same scripts with `playground` | synthetic |
| `reentrymain`, `reentry`, `reentrycstar` | `reentry/sim_reentry.py`, `analyze_reentry.py`, `make_snippet.py` | forest |
| `profitratio`, `milksel`, `milkprofit` | `milk/sim_milk.py`, `analyze_milk.py`, `analyze_xc.py`, `make_snippet.py` | forest |
| `q3`, `q3prior` (strictly better newcomers) | `core/q3_strict.py`, `core/analyze_q3_strict.py`, `referral/run_q3_r4.sh`, `referral/q3_r4_analyze.py` | both |
| `lockin`, `sellabels` | `lockin/lockin.py`, `lockin/analyze_lockin.py` | both |
| `freshwindow` | `freshwindow/freshwindow.py`, `freshwindow/analyze_freshwindow.py` | both |
| `spectralmanyarm` (repairs of the spectral learners, subsample-then-explore) | `manyarm/manyarm.py`, `manyarm/analyze_manyarm.py` | both |
| `scorecard`, `scorecardb2`, `scorecardb13`, `scorecardsens` | `scorecard/scorecard.py`, `scorecard/analyze_scorecard.py` (B2 columns from `attack_profit/`) | forest |
| `scorecardsyn` | `scorecard/scorecard.py playground` | synthetic |
| `scorecardpublic`, `scorecardpublicb2` (plug-in scorecard, black-box attacker) | `scripts/scorecard_synthetic.sh` (`plugin/scorecard_public.py`) | synthetic |
| `scorecardforestbb`, `scorecardforestbbb2` | `plugin/scorecard_public.py forest` | forest |
| `smoothness` | `cohort_feedback/part1_smoothness.py`, `bandits/exp1_smoothness.py`, `cohort_feedback/make_tables.py` | forest, plus as-of labels |
| `effstruct` | `cohort_feedback/part2_effdim.py`, `make_tables.py` | forest |
| `smoothness-control`, `effdim` | not in this package (see below) | forest |
| `replay2` (bandit on the real graph) | `referral/c2_instance.py` on top of `bandits/exp2_bandits.py`, `bandits/exp2_controls.py` | forest |
| `leak` (regret against reconstruction) | `cohort_feedback/part3a_identifiability.py`, `part3c_tradeoff.py`, `make_tables.py` | synthetic |
| `kdistinct` | `kdistinct/kdistinct.py`, `kdistinct/make_outputs.py` | synthetic |
| `op3` (cohort families, explore-then-commit) | `bandits/exp4_op3_cohort_sim.py`, `bandits/make_tables.py` | synthetic |

Not in this package: the planted-rate power control of table `smoothness-control`; the kernel
effective dimension of table `effdim` (it depends on a module of the private analysis repository);
the script that draws the closed-form figure `credit`; the real-data table `verifier`; and the
real-data analyses of Section 5 of the paper (tables `outcomes`, `r1`, `quality`, `qualityfc` and
figure `r1`), which are not simulations. The real-data analysis scripts of Section 5 are provided
together with the forest under the data use agreement. Section 3 of `REPRODUCE.md` lists every
item that cannot be regenerated from this package, with the reason.

The synthetic-world tables of the paper were computed on the graph released here
(`data/synthetic/graph_export.public.json`). Three levels of checking exist, and `REPRODUCE.md`
states per item which one applies. Groups A to E: in the reproduction pass of 2026-11-11, from a
clean copy of this package with the private data unreachable and the pinned versions, the stored
per-seed outputs were reproduced bit for bit, except three analyses whose Monte Carlo means and
interval ends match to about two digits. Groups F to H (the cohort simulators and the fresh-window
design): compared at printed precision in an earlier pass on other interpreter and library
versions. Groups I and J (the plug-in scorecard and the many-arm table) were added after both
passes and have been through none; their numbers were produced once, by the authors' own runs.
`REPRODUCE.md` lists every table and figure of the paper, says which can be regenerated from this
package, and gives the commands.

## What needs the private forest, and how to request it

The forest world is the REP Web invite forest: 35,991 pseudonymized users and 30,808 invite edges
with bucketed attributes. Attribute k-anonymity does not protect graph structure, so the forest is
not public. It is shared with researchers only once a legal review of the basis for sharing is complete, and then under a data use agreement that forbids
re-identification; only aggregates over at least five users are published.

To request access, contact the authors through the repository issues or the corresponding address
on the paper, stating the affiliation and the intended analysis.

With the data, point any script at the directory that holds `nodes_user.parquet` and
`edges_invited_by.parquet`:

```sh
python -I sim_profit.py forest --data-dir /path/to/rep_web
# or
REP_BENCH_DATA_DIR=/path/to/rep_web python -I sim_profit.py forest
```

Two analyses (`cohort_feedback/part1_smoothness.py` and what depends on it) also read as-of label
files; give their directory with `--aux-dir` or `REP_BENCH_AUX_DIR`.

Without the data every forest run stops with:

```
the forest world needs the REP Web data, shared under a data use agreement once that legal review is complete. Pass --data-dir PATH
or set REP_BENCH_DATA_DIR ...
```

The calibration of the forest world (the latent correlation chi of Section 4.3) is stored in
`configs/calibration.json` with the two published values, so that the forest runs do not need to
redo it; `core/calibrate.py` recomputes it from the data.

## Reproducing the paper's runs

Seeds are fixed in the code and listed in `configs/seeds_and_grids.json`. The paper uses 20 seeds
per configuration (10 for the B3 designs) and reports 95% percentile bootstrap intervals over seed
means. Full runs take minutes to hours on about ten cores; the commands and environment variables
are in each directory's `README.md` and in the docstring of each script.

## Citation

[arXiv:2612.38047](https://arxiv.org/abs/2612.38047) · [DOI:10.48550/arXiv.2612.38047](https://doi.org/10.48550/arXiv.2612.38047) · [BibTeX](../README.md#cite) · [CITATION.cff](../CITATION.cff)

## Licence

Code: Apache 2.0 (`LICENSE`). Synthetic graph, tables and documentation: CC BY 4.0 (`LICENSE-DATA`).
