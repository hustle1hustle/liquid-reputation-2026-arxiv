# Task (B1): predictive validity, synthetic harness check

Status: synthetic harness check, not used in the paper. The paper answers benchmark question B1
(does standing predict future quality) in Section 5; the real-data B1 task is [tasks/real_fanout/](../real_fanout/).

**Question.** Do attested tiers add predictive lift over the best simple baseline?

**Formal target.** AUC lift = AUC(attested-tier model) minus the best AUC among simple baselines,
with a 95% interval over seeds, as a function of sigma and rho.

**Part A, leakage check.** All scorers at chance on uniform endorsements (expected): held-out
endorsement-link AUCs range from 0.479 to 0.512 over common neighbours, Adamic-Adar,
preferential attachment and a tier logistic regression, 10 seeds.

**Part B, shared-room outcome (SYNTHETIC).** Predict whether two accounts share a chat room
(6,000 positive and 6,000 negative pairs per seed, half for training). Rooms are archetype-biased
in the generator and the generator's tiers are drawn from the archetype, so at sigma = 0 the
task is circular. The knobs are the ones in [tasks/cold_start/](../cold_start/) (`rep_graphs.experiment`): `sigma` is noise on the
attested signal, `rho` the share of accounts that inflate every self-declared tier to the maximum,
drawn uniformly.

| scorer | features |
|---|---|
| common neighbours, Adamic-Adar, preferential attachment, topology logreg | endorse + invite graph |
| profile logreg | taste cosine, same city |
| declared logreg | self-declared tier pair features + profile |
| attested logreg (`verified` in `results.json`) | attested tier pair features + profile |

Simple baselines = every scorer except attested logreg. Lift is computed per seed against the best
baseline of that seed. Grid sigma in {0, 0.5, 1, 2} by rho in {0, 0.1, 0.3, 0.5}, 10 seeds.

**Run.** `python tasks/predictive_validity/baseline.py` (about 10 s). Writes `results.json` and
`lift.png`.

**Results at sigma = 1, rho = 0.1 (synthetic).** AUC, mean [95% CI].

| scorer | AUC |
|---|---|
| common neighbours | 0.500 [0.500, 0.500] |
| preferential attachment | 0.505 [0.501, 0.508] |
| topology logreg | 0.504 [0.500, 0.508] |
| profile logreg | 0.646 [0.640, 0.653] |
| declared logreg | 0.648 [0.642, 0.654] |
| attested logreg | 0.652 [0.646, 0.657] |
| **lift of attested over best baseline** | **+0.003 [+0.001, +0.005]** |

Best baseline per seed: declared logreg in 7 of 10 seeds, profile logreg in 3.

**Lift across the grid** (mean): it is at most +0.011 anywhere. At sigma = 1 it is +0.001 at
rho = 0, +0.003 at 0.1, +0.004 at 0.3 and +0.005 at 0.5. At sigma = 2 it is -0.001 at every rho,
with intervals that include 0. In the oracle setting (sigma = 0) it reaches +0.011 at rho = 0.5.

Read: almost all of the signal for this outcome is already in the non-tier profile features
(0.646). The attested tiers add a lift that is small, grows with misreporting of the declared
tiers, and disappears when the attested signal is as noisy as sigma = 2. On this generator that
is a property of the planted structure and says nothing about real users.
