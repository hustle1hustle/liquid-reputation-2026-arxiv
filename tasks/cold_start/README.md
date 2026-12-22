# Task (B3): newcomer ranking, synthetic harness check

Status: synthetic harness check, not used in the paper. The paper answers benchmark question B3
(how fast are better newcomers discovered) in Section 8, by simulating selection, lock-in and
exploration; this check is a static precision@k comparison on rep-synth.

**Question.** Can a strong newcomer be found next to incumbents with long histories,
and how much of that survives when the attested signal is noisy and the self-declared one is
inflated?

**Formal target.** precision@k for an intent among newcomers (last 10% by join order), and the
newcomer minus established gap, as functions of sigma and rho.

**Setup (SYNTHETIC).** Newcomers = the newest 10% of accounts (1,000). Their incoming
endorsements are hidden (827 edges), as if they just arrived. Ground truth is the generator's
latent archetype, which exists only in synthetic data:

- `ai_power`: relevant = power-user or builder (score 2 x AI tier + travel tier)
- `luxury_trip`: relevant = luxury or nomad (score 2 x travel tier + mobility tier)

**Circularity knobs** (`rep_graphs.experiment`):

- `sigma`: noise on the attested signal, tier = clip(round(generator tier + N(0, sigma^2))).
  At sigma = 0 the ranker sees the generator's tiers. Relevance follows the latent archetype
  only with probability 0.6 and is otherwise an independent coin at the same rate, so even then
  it is not an oracle. It is drawn as a dashed reference line and left out of the tables.
- `rho`: share of accounts that inflate every self-declared tier to the maximum. Before
  misreporting the declared signal is an independent noisy proxy at the same sigma. Misreporters
  are drawn uniformly.
- `newcomer_skew`: off by default. Reported as its own panel, where a newcomer is 5 times as
  likely as an established account to misreport (same overall rho).

Grid: sigma in {0, 0.5, 1, 2} crossed with rho in {0, 0.1, 0.3, 0.5}, 10 seeds, mean and 95%
t-interval. Defaults for the summaries: sigma = 1, rho = 0.1.

Rankers, all with the same intent weights: observed degree, PageRank on the observed graph,
attested (attested tiers; key `verified` in `results.json`), `declared` (self-declared tiers), `declared_graph` (z-scored declared
score plus z-scored log PageRank).

**Run.** `python tasks/cold_start/baseline.py` (about 10 s). Writes `results.json` and
`sigma_rho.png`.

**Results at sigma = 1, rho = 0.1 (synthetic).** precision@50, mean [95% interval over seeds].

| pool / intent | base rate | degree | PageRank | attested | declared | declared + graph |
|---|---|---|---|---|---|---|
| newcomers / ai_power | 0.23 | 0.23 [0.21, 0.24] | 0.30 | 0.41 [0.37, 0.46] | 0.29 [0.24, 0.34] | 0.36 [0.33, 0.39] |
| newcomers / luxury_trip | 0.21 | 0.23 [0.22, 0.24] | 0.22 | 0.50 [0.45, 0.54] | 0.34 [0.29, 0.39] | 0.36 [0.33, 0.40] |
| established / ai_power | 0.23 | 0.23 [0.22, 0.25] | 0.24 | 0.45 [0.40, 0.50] | 0.34 [0.30, 0.38] | 0.30 [0.26, 0.34] |
| established / luxury_trip | 0.20 | 0.26 [0.24, 0.29] | 0.16 | 0.46 [0.39, 0.52] | 0.30 [0.26, 0.33] | 0.34 [0.30, 0.39] |

PageRank has no interval because the observed graph is fixed across seeds.

**Noise on the attested signal** (rho = 0.1, newcomers, attested p@50): ai_power 0.56 [0.50, 0.61] at sigma = 0.5, 0.41 [0.37, 0.46] at 1, 0.34 [0.29, 0.39] at 2; luxury_trip 0.52, 0.50, 0.42. At sigma = 0 (generator tiers): 0.74 for ai_power and 0.48 for luxury_trip; the independent label component keeps this below 1.

**Misreporting** (sigma = 1, newcomers, p@50, attested / declared):

| rho | ai_power | luxury_trip |
|---|---|---|
| 0 | 0.40 / 0.46 | 0.49 / 0.50 |
| 0.1 | 0.41 / 0.29 | 0.50 / 0.34 |
| 0.3 | 0.39 / 0.24 | 0.46 / 0.27 |
| 0.5 | 0.40 / 0.25 | 0.48 / 0.23 |

At rho = 0 the attested and declared rankers are 0.40 [0.35, 0.46] and 0.46 [0.41, 0.51] on ai_power: both are noisy proxies of the same latent type. The attested signal is flat in rho because the model assumes an attested tier cannot be inflated. Coverage is not swept: 92.8% of rep-synth accounts hold at least one attested claim.

**Newcomer gap** (sigma = 1, rho = 0.1, newcomer minus established p@50): attested -0.04 [-0.11, +0.04] on ai_power and +0.04 [-0.02, +0.10] on luxury_trip. Hiding newcomers' incoming endorsements does not change the tier rankers, so the gap reflects which relevant accounts happen to be newcomers.

**newcomer_skew panel** (skew 5, sigma = 1, ai_power, declared): newcomer p@50 0.24 [0.19, 0.30] at rho = 0.1 against 0.29 uniform, and the newcomer minus established gap -0.11 [-0.17, -0.05] against -0.05 uniform. At rho = 0.3 and 0.5 the gap is -0.02 and +0.02.

**Related.** Exposure on a graph under k-anonymous cohort feedback is Problem 9.2 (Section 9.4)
of the paper ([OPEN-PROBLEMS.md](../../OPEN-PROBLEMS.md)).
