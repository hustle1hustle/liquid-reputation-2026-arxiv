# Liquid Reputation for a World of Agents

Companion repository to [Liquid Reputation for a World of Agents: Newcomer Exploration, Revocation, and the Cost of Re-entry](https://replabs.si/research/liquid-reputation)
by Max Choly, Denis Dubynin, Michal Valko, Carina Sadova, Vasily Sumanov.

[arXiv:2612.38047](https://arxiv.org/abs/2612.38047) · [DOI:10.48550/arXiv.2612.38047](https://doi.org/10.48550/arXiv.2612.38047) · [CITATION.cff](CITATION.cff)

See [REPRODUCE.md](REPRODUCE.md) for the available checks and their limits. The pseudonymized REP Web invite forest is not in this repo. It is available to researchers under a data use agreement (see DATACARD.md). Machine-checked Lean sources: `artifact/lean/`. Held-out outputs behind the abstract's headline numbers: `artifact/heldout/`.

- The paper: [`paper-short/liquid-reputation-main.pdf`](paper-short/liquid-reputation-main.pdf). The main PDF has 81 pages. The accompanying technical report has 145 pages:
  [`paper-short/liquid-reputation-supp.pdf`](paper-short/liquid-reputation-supp.pdf). Builds and checks: [`paper-short/README.md`](paper-short/README.md).

## Benchmark data and scope

**rep-synth provenance.** One seeded simulation generated the graph and all 10,000 profiles. It used no personal profile as input. A rerun from the seed reproduces every profile column. The SYNTHETIC label and the synthetic flag identify the benchmark dataset. They apply to every row, including node 0.

**Benchmark graph.** The agent simulations of the paper's synthetic world use a separate draw with the same counts, in [`rep-bench/data/synthetic/`](rep-bench/data/synthetic/). Its account 0 is set by hand to the attested profile of one of the authors, with that author's consent, as levels only.

This repository includes both graphs, the simulation harness with the black-box attacker, the prompts, code and raw runs of the language-model markets, three synthetic harness checks and selected stored outputs. [REPRODUCE.md](REPRODUCE.md) distinguishes stored outputs from experiments that can be run with the included inputs.

## Abstract

Agents now hire and pay other agents, yet a new identity costs at most a few cents, so the exposure a platform gives newcomers can be obtained repeatedly. We study how reputation can coordinate such markets, with a proof, simulations seeded by the graph of REP Web, a 35,991-account attestation platform, evidence from 3.4 million registered accounts of a REP mini-app and 1.23 million public ERC-8004 agent identities, a synthetic market of LLM agents and a benchmark. First, two rules that each work alone, exploring newcomers and revoking a cheater with its backers, combine to reward cheaters who return under new names: in simulation with a nominal 200-provider exploration sample, a returning ring averages at most 4.4% of selections under either rule and 20.8% under both. Second, a sufficient condition: if a platform bounds the selections a new identity can receive, identities that never succeed earn no positive expected net profit of their own once each costs at least that exposure's worth to a fraud. Below that price the outcome depends on detection and revocation delay. A probation stage supplies the bound, with its counting statements checked in Lean, and cuts the interaction on held-out seeds from 13.7 and 23.0 points to 0.1. It does not cover an identity that earns a record and then defects. Third, in a pre-specified simulation of thirteen policies, honest continuation with viable entry was supported in 2 (known end) and 7 (unannounced end) of 120 primary cells under one exploration ranker, all at the highest fee tested, and none under the other. Fourth, repeat-deal ranking raises LLM agents' success rate by 24 percentage points over a random list in rounds 6 to 30. Over all 30 rounds, cost per solved task falls to a third. Our benchmark asks any reputation rule three questions. We pose an open problem: newcomer exposure as a graph bandit with only cohort aggregates as feedback.

### Abstract numbers

Each printed digit in the abstract, and the file in this repo that holds it. A share stored as a fraction is the printed percent after multiplying by 100 and rounding to one decimal.

| printed | file |
|---|---|
| 35,991 accounts | `tasks/real_fanout/effective_dimension.json` key `rep_web_invite_forest.nodes` (value 35991) |
| 3.4 million mini-app accounts | `paper-short/sections/telegram.tex` reports 3,411,658 registrations as of 2025-10-09 and 3,424,906 in the 2026-12-06 extract. These are snapshots of the same mini-app. Neither account table is included. |
| 1.23 million ERC-8004 identities | The paper prints the exact count 1,233,542 in `paper-short/sections/erc8004.tex`. The registry extract is not in this repo. |
| 200 | Nominal exploration sample size. A design choice, not a measured output. |
| 4.4% | `artifact/heldout/summary_C.json`, key `tau2 cell R2=0 R3=SUB-200 (level) ring_share`, array `dev`, first entry 0.043708952436798294. That is the larger single-rule development cell. The other single-rule development cells in the same file are smaller. |
| 20.8% | Same file, key `tau2 cell R2=1 R3=SUB-200 (level) ring_share`, array `dev`, first entry 0.20814346641113435. |
| 13.7 | Same file, key `tau2 I23 TS-all ring_share`, array `heldout`, first entry 0.1367929624331985. Seeds 100 to 119, delay 2. |
| 23.0 | Same file, key `tau2 I23 SUB-200 ring_share`, array `heldout`, first entry 0.23041410329086115. Same seeds. |
| 0.1 | `artifact/heldout/tables_P1.json`. Key `I23 tau=2 TS`, array `rule`, first entry 0.000927778500356292. Key `I23 tau=2 SUB`, array `rule`, first entry 0.0012319494611108418. Both print as 0.1. |
| 2, 7, 120 | `artifact/honesty/`: run `cd artifact/honesty/report && python3 check_primary_independent.py`. It rebuilds the 240 decisions and 120 entry rows per ranker from the stored runs and prints the supported counts (2 and 7 for SUB-200, known and unannounced end). [The 120 histories](artifact/honesty/report/records.csv) give deals and successes before each evaluation branch. Check their summaries with [check_histories.py](artifact/honesty/report/check_histories.py). |
| 24, rounds 6 to 30 | `artifact/llm_market/results_conf.json`, key `primary`, entry `H1 success C1 - C6`. Repeat-deal ranking versus a random list in the preregistered window gives 0.2407 [0.2226, 0.2579], or +24.1 [22.3, 25.8] percentage points, rounded to 24 in the abstract. Model agents only. |
| A third, all 30 rounds | Same file, key `primary`, entry `H2 log USD/solved C1/C6`. The geometric mean of the 16 paired ratios for cost per solved task is 0.33 [0.27, 0.41]. |

A file-and-line pointer for a number that is not in the abstract: the break-even fee of the ring under SUB-200 at delay 2 is `joint/out_review1207/fresh_start_accounting.md` line 12 (191.4 when every identity is charged, 195.6 when the first ten are exempt). The `s_hat` on that line is 23.31, which is a different quantity from the abstract's 23.0.

## Three benchmark questions and five findings

- **B1.** Does standing predict later outcomes?
- **B2.** What profit can an attacker expect from acquiring standing and then defecting?
- **B3.** How many rounds does a strictly better newcomer need to reach the shortlist? The benchmark tracks selection and service (a successful deal) separately.

Costs are in units of c, the price of the cheapest seed-bearing fact. Unless stated otherwise,
the simulations are seeded by real data. The held-out seeds are 100 to 119.

| finding | headline (from the paper's Appendix A) |
|---|---|
| R1: admit only costly facts | break-even 0.33c to 3.11c, ratio 9.3 [7.6, 11.5] (9.83 held-out); reverses on the synthetic graph |
| R2: bind to a person, mark funders | at a delay of two rounds a re-entering ring loses 168 [125, 219] per round once a person costs 10c; with free persons under immediate revocation the loss is not established on held-out seeds |
| R3: explore, arrivals included | a better newcomer shortlisted in 20 of 20 seeds, and in 20 of 20 held-out |
| the first attack pays | under standing above 0.84c (0.623c held-out) while persons are free |
| the rules conflict | R2 x R3 on the ring's share: +9.5 [+6.2, +12.9] points (+13.7 held-out); with probation +0.1 (held-out +0.1) |

On the real records (B1), standing is tested against an account's own history; the question stays open there.

## Provenance of the real data

The platform computes each REP Web attestation from public ledgers, exchange APIs and platform APIs; the export holds the resulting buckets, and no family carries a signature or a proof in the export (Table 3 of the paper). Two tiers:

- Tier 1 (payment, on-chain activity, trading; 61.2% of users hold at least one). The wallet is bound to the account by a signature at linking (SIWE or ed25519), and the figures sit on a public ledger or a public exchange API, so a third party holding the address list under the data use agreement can re-derive them.
- Tier 2 (X with Moni metrics, Farcaster and Telegram via OAuth snapshots and partner imports). Platform-attested: computed by the platform from API responses and unsigned.

## Glossary for ML readers

| term | meaning here |
|---|---|
| wallet, wallet linking | a public/private key pair that holds crypto assets; linking means the user signs a challenge with the key, which proves control of the address |
| SIWE | Sign-In with Ethereum: log-in by signing a standard message with an Ethereum wallet (EIP-4361); ed25519 is the same idea for Solana wallets |
| on-chain | recorded on a public blockchain ledger, so anyone can read and recompute it |
| gas, fees | the transaction fees a wallet has paid on-chain; the paper's payment buckets, and the price of the cheapest seed-bearing attested fact |
| perps | perpetual futures traded on crypto exchanges (Hyperliquid and others); trading attestations count this activity |
| Polymarket | an on-chain prediction market; positions settle publicly |
| DeFi, DEX, LP | decentralized finance: lending, staking, exchanges run by smart contracts (DEX), and liquidity provision to them (LP) |
| TON | the blockchain used by Telegram wallets |
| jetton | a token on TON, the TON analogue of an ERC-20 token |
| NFT | a unique token on a blockchain, often a collectible |
| soulbound token | a token that cannot be transferred, used as a credential tied to one wallet |
| Telegram Stars | Telegram's in-app currency, bought with real money |
| Farcaster | a decentralized social network whose accounts are tied to Ethereum addresses |
| Moni | a third-party service that scores X accounts by the quality of their followers |
| zkTLS, notary | a protocol that lets a user prove what a website returned over TLS, with a notary co-signing the session, and reveal only chosen fields; the target provenance for future attestations |

## Reproduce

Use Make and a Python 3.11 virtual environment with `requirements-py311.txt`. For Python 3.12 or later, use `requirements.txt` instead.

```bash
python3 -m pip install -r requirements-py311.txt -e ".[notebook]"
make reproduce
```

`make reproduce` runs the three synthetic harness checks over 10 seeds into `tasks/*/results.json`, builds the figures and executes `notebooks/01_explore.ipynb`. Run in a disposable copy because it overwrites results. Set `SEEDS=5` for a faster pass with different numbers. The original run used Python 3.14. The check recorded in `requirements-py311.txt` reproduced the committed `results.json` files byte for byte on Python 3.11.15. `make reproduce` took about 300 s on a laptop.

Load a graph:

```python
from rep_graphs import load_synthetic
G = load_synthetic()                                # networkx MultiDiGraph, SYNTHETIC, 10,000 nodes
nodes, edges, rooms = load_synthetic(as_="pandas")  # three tables
data = load_synthetic(as_="pyg")                    # needs: pip install -e ".[pyg]"
```

`latent_archetype` is the generator's label: use it for evaluation only. `load_rep_web()` reads the REP Web parquet the same way and raises if those files are absent. They are not in this repo. A copy under the data use agreement is passed as `path=` or `REP_WEB_DIR`. `load_telegram()` reads the launch base described in the paper’s Telegram appendix. It raises `FileNotFoundError` when the external node table is absent.

### Which targets need the data use agreement

| command | data |
|---|---|
| `make reproduce`, `make check`, `make results`, `make figures`, `make notebook` | Shipped synthetic data: `graphs/synthetic/`, `tasks/manipulation_cost`, `tasks/predictive_validity`, `tasks/cold_start`, `figures/make_*.py`, `notebooks/01_explore.ipynb`. |
| `make data` | Shipped `artifact/graph/graph_export.json`. Rebuilds `graphs/synthetic/*.parquet`. |
| `make real` | Needs `ATT=` set to a directory of REP Web parquet from the data use agreement. Runs `tasks/real_fanout/baseline.py` and `tasks/real_fanout/effective_dimension.py`. |
| `tasks/real_fanout/` | The committed aggregate JSON is in this repo. Regenerating it needs the same data use agreement files, through `load_rep_web()`. |
| `python3 paper-short/make_paper_figures.py` | `fig_r1` reads the committed `tasks/real_fanout` JSON. `fig_r7_attack_credit` runs when `COA_DIR` points at a directory of those aggregates. `fig_q1_sim` and `fig_q4_sim` run when `ABM_DIR` does. If a variable is unset, the script prints a skip line and continues. |

## Lean

```bash
cd artifact/lean && lake build
```

The file `artifact/lean/lean-toolchain` pins `leanprover/lean4:v4.35.0`. `lake` has to come from a Lean install that reads that file. `Paper.lean` imports `Paper.Basic`, `Paper.Delegation`, `Paper.FreshStart`, `Paper.BuildOrBuy`, `Paper.Probation` and `Paper.Review1207`.

`artifact/lean/tools/lean1.sh` elaborates one file under an RSS cap, for example `tools/lean1.sh Paper/Basic.lean` from `artifact/lean`. It does not call anything outside this repository.

## TeX and the Jolt verifier

The paper builds with `pdflatex` and `bibtex` on `PATH`. The scripts also look in `~/Library/TinyTeX/bin/universal-darwin` when `pdflatex` is not on `PATH`.

```bash
sh paper-short/build_supp.sh && sh paper-short/build_main.sh && sh paper-short/build_supp.sh
```

The two documents cross-reference each other, so the supplement is built twice. `python3 paper-short/check_main_numbers.py` checks that every number in the hand-written main-body and appendix files occurs verbatim in the long text.

The Jolt verifier binary shipped here is macOS arm64 only: `artifact/jolt/bin/partner-verify-macos-arm64`. `artifact/jolt/verify.sh` selects that binary on Darwin arm64 and exits 2 on any other platform.

## Data

| graph | where | status |
|---|---|---|
| rep-synth v0.1.0, synthetic (10,000 nodes, 18,992 edges) | [`graphs/synthetic/`](graphs/synthetic/), card in [DATACARD.md](DATACARD.md) | in this repo |
| benchmark graph of the paper's synthetic tables (10,000 accounts, 18,992 edges) | [`rep-bench/data/synthetic/`](rep-bench/data/synthetic/), [datasheet](rep-bench/DATASHEET.md) | in this repo |
| REP Web, pseudonymized, 35,991 users and 30,808 invite edges; the paper’s invite forest | not in this repo | available only under a data use agreement |
| Telegram launch base, 3,411,658 registered accounts, node attributes only | schema in `graphs/telegram/schema.json` | node table excluded |
| Farcaster sample, production exports | not in this repo | not in this repo |

How we decide what can leave our infrastructure: [PRIVACY.md](PRIVACY.md).

## Repo map

| path | what |
|---|---|
| [`paper-short/`](paper-short/) | the paper: sources, the main PDF and the technical report |
| [`figure-replay/README.md`](figure-replay/README.md) | Redraw seven paper plots from saved summary coordinates. |
| [`rep-bench/`](rep-bench/) | the simulation harness: mechanisms, plug-in interface, black-box attacker, scorecards, tests |
| [`artifact/llm_market/`](artifact/llm_market/) | the language-model markets: prompts, code, raw runs, results |
| [`joint/`](joint/) | the joint simulator of the three rules and its analyses (per-seed outputs are regenerated, not committed) |
| [`graphs/`](graphs/) | the `rep_graphs` loader and rep-synth. The REP Web forest is not in this repo. |
| [`tasks/`](tasks/) | `real_fanout/` (the real-data B1 task, aggregate results), `public_b1/` (B1 on a public rating network), synthetic harness checks |
| [`artifact/`](artifact/) | proofs over a sibling build of the synthetic graph; viewer in `artifact/viewer.html`; Lean sources in `artifact/lean/`; held-out outputs in `artifact/heldout/` |
| [`review/CLAIMS-TRACE.md`](review/CLAIMS-TRACE.md) | each recorded claim and the file in this repo that holds it |
| [`SCHEMA.md`](SCHEMA.md), [`DATACARD.md`](DATACARD.md), [`PROTOCOL.md`](PROTOCOL.md), [`PRIVACY.md`](PRIVACY.md), [`OPEN-PROBLEMS.md`](OPEN-PROBLEMS.md) | schema, datasheet, scoring protocol, threat model, open problems |

### Cite

```bibtex
@misc{rep2026liquid,
  title = {Liquid Reputation for a World of Agents: Newcomer Exploration, Revocation, and the Cost of Re-entry},
  author = {Choly, Max and Dubynin, Denis and Valko, Michal and Sadova, Carina and Sumanov, Vasily},
  year = {2026},
  eprint = {2612.38047},
  archivePrefix = {arXiv},
  primaryClass = {cs.MA},
  doi = {10.48550/arXiv.2612.38047},
  url = {https://arxiv.org/abs/2612.38047}
}
```

### License

| path | license |
|---|---|
| code (`graphs/rep_graphs/`, `graphs/synthetic/*.py`, `tasks/`, `figures/*.py`, `notebooks/`, `artifact/tools/`, `joint/`, `rep-bench/` code, `artifact/llm_market/` code) | Apache-2.0, see [LICENSE](LICENSE) |
| data and figures (`graphs/synthetic/` data files, `rep-bench/data/`, `rep-bench/results/`, `artifact/llm_market/` runs and results, `artifact/graph/`, `artifact/viewer.html` except the embedded Jolt transcript, `figures/` images, `tasks/*/results.json` and plots), and the text in `paper-short/` | CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA) |
| `artifact/jolt/` (binaries, guest programs, proofs, transcript) and the transcript embedded in `artifact/viewer.html` | REP materials are for verification only. See [LICENSE-DATA](LICENSE-DATA) and the third-party notices for applicable terms. |

### Contact

Corresponding author: Max Choly, choly@replabs.si.
