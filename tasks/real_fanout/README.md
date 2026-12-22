# Real-data task: B1 on REP Web (inviting and behavioural proxies after week T)

Status: exploratory, not preregistered. Runs on real, pseudonymized REP Web data.
Those files are not in this repo. They are available under a data use agreement (`load_rep_web()`, or `REP_WEB_DIR`). The inviting task was designed after the export was available; the designs
for the further outcomes were fixed after the diagnosis of attestation weeks below and before any
model was fitted on them. Aggregate results:
`results.json`, `results_snapshot_att.json`, `results_dated_snapshot_att.json`,
`results_confound_check.json`, `results_quality_*.json`, `mde.json`, `effective_dimension.json`,
and from the earlier runs `results_new_award.json`, `results_new_award_onchain_trading.json`.

**Question.** Benchmark question B1 of the paper (Section 5): with features fixed at a cut-off
week T and outcomes observed after it, do attested facts, and the standing computed from them,
predict outcomes beyond activity, engagement and graph baselines? The export contains no label of
quality: no task or interaction outcome, no refund or chargeback, no fraud, ban or revocation
flag, no rating and no login record. What it dates are invitations and the week in which the
platform recorded each attestation. So the outcomes here are behavioural proxies (inviting, a fee
level-up, a new connection), none of which measures whether an account serves counterparties
well, and whether standing predicts quality is untested on real data.

**Data.** REP Web export of 2026-10-30: 35,991 users, all 30,808 invite edges with ISO week.
Outcome window: from the week after T to 2026-W44. Cut-offs T = 2026-W38, W39, W40.

**What the attested profile is.** REP Web awards ("achievements"; attestations in the paper) are
facts the platform issues after a user connects an account or a wallet; the export carries each
award's family and level, not its evidence (signature, on-chain record or account check), so
"attested" here means issued by the platform, not independently re-checked. Families: X and
Farcaster accounts (social), on-chain activity on Ethereum, BNB, Base, Arbitrum and others
(onchain), perpetuals and prediction markets (trading). Each award has a level. The profile keeps,
per family, the highest level held: att_social and att_onchain in {0, 1, 2+}, att_trading in
{0, 1+}. Referral-type awards (earned by inviting) are excluded everywhere.

**What an attestation week is (paper, Section 5.1).** For the 8,791 users with dated attestations
the export gives 241,328 dated rows. The week is the week in which the platform recorded the
fact, not the week of the behaviour it records: 71.0% of the rows fall in the user's first dated
week, which for invited users is the join week, when a wallet's whole history is turned into facts
at once. Later weeks are dominated by platform schedule. Forty-four fact types first appear in
2026-W37 or later and arrive within one or two weeks for every user with a matching wallet or
account, and in W39 and W40 fee facts were computed for wallets that had been connected earlier.
Of the attestations recorded after W38, W39 and W40, 55%, 61% and 71% sit in two weeks. Outcomes
built from "a new attestation after T" therefore mostly record when the platform computed a fact,
and they are gated by wallet connection, which is what the attested profile encodes.

**Population.** The export dates awards only for its
Telegram-linked users (8,791 of 35,991); for everyone else the award week is empty. So only for
those users can the attested profile and engagement be placed before T. `baseline.py` evaluates on
the users present at T whose awards are dated: 8,143, 8,482 and 8,550 users per cut-off. The
graph features use the whole forest at T.

**Population correction.** Users with no inviter have no join date, so the population above
counts every such user as present at every cut-off; 144, 56 and 41 of its users hold no
attestation at T and joined later. `quality_outcomes.py` restricts to users who hold an
attestation at T (7,999, 8,426 and 8,509 users). This lowers the activity AUC at W38 from 0.783
to 0.759 and leaves the lift of the profile on inviting unchanged (-0.001, -0.015 and -0.017 at
the three cut-offs, every interval containing 0). The `*_paperpop` result files keep the
population of `baseline.py`.

**Features (all as of T).**
- activity: log1p(invites so far), log1p(invites in the two weeks before T), has inviter;
- engagement: dated awards up to T (bucket), distinct award weeks (bucket), weeks since the last award (bucket);
- att: the attested profile;
- standing (`quality_outcomes.py` only): the paper's operator on the forest as of T, with seed
  mass from the attestations dated up to T, conserved transport at w = 0.5 and alpha = 0.85. The
  27,200 users whose attestations are undated carry no seed as of T, so this is standing as it can
  be placed in time, not standing on the full forest.

The test is nested, in one model class: activity, then + engagement, then + att (and + standing),
with logistic regression and with gradient-boosted trees.

**Graph scorers.** Invites so far; preferential attachment; recency diffusion (the recent-inviter
indicator diffused on the forest, no labels); label propagation from the training half's labels
(Zhou et al., 2003); personalized PageRank on the forest with teleport proportional to attested
mass; DeepWalk/NetMF embedding (uniform walks, PPMI + SVD, Qiu et al., 2018) plus activity;
SIGN-style two-hop mean features of activity and engagement plus an MLP (a precomputed
GraphSAGE-mean).

**Protocol.** Split design: 10 stratified 50/50 splits per cut-off; learned scorers fit on one
half and every scorer is scored on the other. Intervals: 95% corrected resampled t over the splits
(Nadeau and Bengio, 2003), which account for the overlap between splits. Forward-chaining design
(`quality_outcomes.py`): fit at cut-off T1 on the outcome in (T1, T1 + h], evaluate at
T2 = T1 + h on the outcome in (T2, T2 + h], with features and forest as of each cut-off, for h = 2
(W38 to W40, W40 to W42) and h = 3 (W38 to W41); intervals are bootstraps over test users
clustered by inviter. A lift counts as detected when its interval excludes 0 in both model
classes. Each design runs 18 outcome and cut-off tests per feature without correction, so one
detection among the behavioural outcomes is what chance alone gives.

```bash
python tasks/real_fanout/baseline.py --path /path/to/rep_web --att /path/to/att_asof_dir   # results.json
python tasks/real_fanout/baseline.py --path /path/to/rep_web --T 2026-W39                  # results_snapshot_att.json
python tasks/real_fanout/baseline.py --path /path/to/rep_web --att /path/to/att_asof_dir --att-snapshot --T 2026-W39 --out results_dated_snapshot_att.json
python tasks/real_fanout/baseline.py --path /path/to/rep_web --att /path/to/att_asof_dir --att-snapshot --all-users --out results_confound_check.json
python tasks/real_fanout/baseline.py --path /path/to/rep_web --att /path/to/att_asof_dir --outcome new_award                  # results_new_award.json (earlier run)
python tasks/real_fanout/baseline.py --path /path/to/rep_web --att /path/to/att_asof_dir --outcome new_onchain_trading_award  # results_new_award_onchain_trading.json (earlier run)
python tasks/real_fanout/quality_outcomes.py --path /path/to/rep_web --aux /path/to/aux_dir --raw /path/to/raw_dir --design split
python tasks/real_fanout/quality_outcomes.py --path /path/to/rep_web --aux /path/to/aux_dir --raw /path/to/raw_dir --design nobatch
python tasks/real_fanout/quality_outcomes.py --path /path/to/rep_web --aux /path/to/aux_dir --raw /path/to/raw_dir --design forward
python tasks/real_fanout/quality_outcomes.py --raw /path/to/raw_dir --assemble                                                # results_quality_<outcome>.json
python tasks/real_fanout/mde.py                                                                                               # mde.json
python tasks/real_fanout/effective_dimension.py --path /path/to/rep_web
```

Each baseline JSON records a command to run from the repository root. Replace the
`/path/to/...` placeholders with quoted local paths. If `--path` is absent, the loader
uses `REP_WEB_DIR` or `graphs/rep_web/`. The two award outcomes read `labels_asof_<T>.parquet`
from the `--att` directory unless `--labels` specifies a separate directory.

The as-of-T files (`att_asof_<T>.parquet`) and the label files
(`quality_labels_asof_<T>_to_<END>.parquet`) are built from per-award weeks held with the source
export. They are not in the repository: joined with the node file on user_pid they would put about
2,000 users in attribute combinations under 5, so releasing them needs a joint suppression first.
The repository includes the [rep-synth graph](../../graphs/synthetic/) and three synthetic
harness checks for predictive validity (B1), manipulation cost (B2) and newcomer ranking (B3).
For this REP Web task, the release includes code and aggregate results. Access to the
pseudonymized records requires a [data use agreement](../../DATACARD.md).

## Results: inviting (real data; logistic models; mean and 95% interval over 10 splits)

Paper, Section 5.2 and Table 5; population of `baseline.py`.

| cut-off | users / positives | activity | + engagement | + attested profile | lift of att, AUC | lift of att, AP |
|---|---|---|---|---|---|---|
| 2026-W38 | 8,143 / 250 | 0.783 | 0.808 | 0.809 | +0.001 [-0.020, +0.022] | +0.004 [-0.011, +0.019] |
| 2026-W39 | 8,482 / 158 | 0.824 | 0.835 | 0.828 | -0.007 [-0.031, +0.018] | -0.003 [-0.026, +0.020] |
| 2026-W40 | 8,550 / 112 | 0.834 | 0.841 | 0.824 | -0.018 [-0.068, +0.033] | -0.001 [-0.019, +0.017] |

AUC columns are test AUC. Gradient-boosted trees give the same picture (lift of att between
-0.003 and +0.004 AUC, every interval containing 0). Graph scorers at W39: invites so far 0.783,
PPR with attested teleport 0.795, DeepWalk/NetMF + activity 0.791, label propagation 0.443. No
graph baseline exceeds the logistic activity model at any cut-off.
All scorers, with AP, precision@100 and AUC on first-time inviters: `results.json`.

**Reading.**
- On users whose features can be placed in time, the attested profile adds no detectable lift over
  invite activity and award engagement, at three cut-offs and in two model classes. Engagement
  adds a little over activity (W38: 0.783 to 0.808 AUC). This is an exploratory null result.
- On all 34,634 users present at W39, with the export-time profile (taken after T) and no
  engagement control, the profile adds +0.042 [+0.008, +0.077] AUC over the best scorer without it
  (`results_snapshot_att.json`). On the dated users the same export-time profile adds
  -0.008 [-0.040, +0.024] (`results_dated_snapshot_att.json`). The lift sits on users whose
  attestations cannot be dated, where the profile is observed after T and cannot be separated from
  a time leak. A further check with engagement as of T and a Telegram-linked indicator as controls
  on all users is in `results_confound_check.json`.
- Label propagation from training labels is below chance on the dated users (0.43 to 0.44 AUC),
  because future inviters are hubs whose neighbours are their own invitees, who rarely invite. On
  the whole forest the outcome's Dirichlet ratio is 29.42 against a degree-binned null of 29.32
  (z = +0.46), so given degree no smoothness is detected (`effective_dimension.json`; paper,
  Section 9.1).
- Power: the minimum detectable effect is 0.030 to 0.070 AUC (logistic; section below), so the
  pre-specified confirmatory rule of the paper (Section 5.4, lower bound above 0.01) fires only
  for true lifts of about 0.04 to 0.08 AUC.
- Limits: one platform, one proxy outcome, 112 to 250 positives per cut-off; the dated users are a
  selected group (Telegram-linked).

## Behavioural proxies and standing (`quality_outcomes.py`)

Paper, Section 5.3, Table 6 (split design) and Table 24 (forward chaining). Real data,
exploratory. Population: dated users who hold an attestation at T; for the fee level-up, holders
of a fee fact at T. Window from T to 2026-W44.

**Outcomes.** Two outcomes record something a user did after T.
- Fee level-up among users who already hold a fee fact: cumulative fees crossed the next
  threshold between two computations, which needs on-chain spending from a wallet that was already
  connected. It is a proxy for continued economic activity and not for good conduct, since a wash
  trader levels up as well (`results_quality_fee_levelup.json`;
  `results_quality_fee_levelup_nowallet.json` leaves out level-ups in weeks in which the user
  connected a wallet).
- New connection: a further wallet or an X account linked after T, a proxy for returning to the
  platform (`results_quality_new_connection.json`).
- Inviting on the restricted population is the reference row (`results_quality_invites.json`).
- Telegram Stars payments are too few after T (11, 6 and fewer than 5 users) to model.

| outcome | T | users | positives | base AUC | lift of profile | lift of standing | MDE |
|---|---|---|---|---|---|---|---|
| inviting | W38 | 7,999 | 223 | 0.775 | -0.001 [-0.030, +0.028] | +0.001 [-0.012, +0.014] | 0.040 |
| inviting | W39 | 8,426 | 154 | 0.838 | -0.015 [-0.049, +0.018] | -0.002 [-0.011, +0.006] | 0.046 |
| inviting | W40 | 8,509 | 109 | 0.857 | -0.017 [-0.042, +0.009] | -0.003 [-0.016, +0.010] | 0.036 |
| fee level-up, holders | W38 | 4,583 | 305 | 0.578 | +0.018 [-0.006, +0.042] | +0.003 [-0.024, +0.029] | 0.033 |
| fee level-up, holders | W39 | 5,336 | 302 | 0.569 | +0.020 [+0.005, +0.035]* | +0.001 [-0.019, +0.021] | 0.021 |
| fee level-up, holders | W40 | 6,165 | 253 | 0.587 | -0.018 [-0.049, +0.013] | +0.001 [-0.016, +0.018] | 0.044 |
| new connection | W38 | 7,999 | 209 | 0.539 | +0.029 [-0.004, +0.062] | +0.000 [-0.013, +0.013] | 0.046 |
| new connection | W39 | 8,426 | 125 | 0.639 | -0.003 [-0.047, +0.041] | -0.006 [-0.028, +0.017] | 0.061 |
| new connection | W40 | 8,509 | 91 | 0.612 | -0.018 [-0.072, +0.037] | -0.004 [-0.018, +0.011] | 0.076 |

Logistic models; base AUC is activity and engagement; lifts are paired differences over it, mean
and 95% corrected resampled t interval over 10 splits; MDE is the minimum detectable lift of the
profile at level 0.05 and power 0.8; `*` marks an interval that excludes 0 in both model classes.

**Reading.**
- Fee level-up: activity and engagement barely predict it (AUC 0.57 to 0.59). The profile adds
  +0.018, +0.020 and -0.018; one cut-off of three passes the detection rule, it does not pass once
  the batch subtrees are removed, and in the forward-chaining design all three pairs contain 0
  (+0.012, -0.015, -0.018). Standing adds +0.001 to +0.003, every interval containing 0 in both
  designs.
- New connection: the profile adds +0.029, -0.003 and -0.018 and standing 0.000 to -0.006, every
  interval containing 0 in both designs. The best scorer is NetMF plus activity (0.60 to 0.64
  AUC), above every nested model.
- The tests can detect lifts of about 0.02 to 0.05 AUC on the fee level-up and 0.05 to 0.08 for
  the profile on a new connection (0.02 to 0.03 for standing), so the nulls exclude moderate lifts
  and not small ones.
- On all three behavioural proxies, neither the attested profile nor standing adds a detectable
  lift over activity and engagement, under random splits or under forward chaining.

## Outcomes that record the platform's schedule

Three further outcomes are built from attestation weeks: a new attestation after T
(`results_quality_retention*.json`), new attestations in two or more weeks
(`results_quality_repeat*.json`) and a new fee fact (`results_quality_new_fee*.json`). The `_x`
files count only fact types that existed at T. They mostly record when the platform computed a
fact, and they are gated by wallet connection; they are reported and not read as evidence about
users.

| outcome (fact types that existed at T) | T | users | positives | base AUC | lift of profile | lift of standing | MDE |
|---|---|---|---|---|---|---|---|
| new attestation | W38 | 7,999 | 4,577 | 0.655 | +0.042 [+0.025, +0.059]* | +0.038 [+0.031, +0.045]* | 0.024 |
| new attestation | W39 | 8,426 | 4,319 | 0.700 | +0.028 [+0.022, +0.034]* | +0.028 [+0.023, +0.032]* | 0.009 |
| new attestation | W40 | 8,509 | 3,353 | 0.753 | +0.013 [+0.006, +0.021]* | +0.023 [+0.017, +0.030]* | 0.010 |
| new fee fact | W38 | 7,999 | 2,624 | 0.623 | +0.059 [+0.043, +0.074]* | +0.019 [+0.008, +0.030]* | 0.022 |
| new fee fact | W39 | 8,426 | 2,589 | 0.615 | +0.063 [+0.051, +0.076]* | +0.030 [+0.020, +0.041]* | 0.018 |
| new fee fact | W40 | 8,509 | 1,122 | 0.583 | +0.061 [+0.048, +0.074]* | +0.029 [+0.015, +0.043]* | 0.019 |

**Reading.**
- The profile adds +0.013 to +0.063 AUC and standing +0.019 to +0.038, every interval above 0 in
  both model classes, with and without the batch subtrees. This is the gate and not a prediction
  about users: a backfill reaches wallets that are connected, the on-chain level at T says that a
  wallet is connected, and standing carries the same information through its seed.
- Against the best scorer without the profile, a SIGN-style mean MLP on two-hop engagement, the
  lift of the profile is -0.015 to +0.018, and every interval but one, which lies below it,
  contains 0.
- Under forward chaining, with the fact types fixed at T, the lift on a new fee fact holds in two
  of three pairs (+0.014, +0.043, +0.040), which is the wallet gate carried forward; with all fact
  types counted it reverses (-0.009, -0.032, -0.030), because each window carries a different
  rollout.
- **The earlier "new attestation" lift is a platform-schedule artefact.** An earlier version of
  this task reported a second dated outcome, "a new award after T"
  (`results_new_award.json`, `results_new_award_onchain_trading.json`), and read its lift of the
  profile over activity and engagement as a weak positive. That reading is withdrawn. The lift is
  the wallet gate meeting the platform's rollouts and backfills, and no conclusion about users is
  drawn from it. The two files are kept for the record and are not used in the paper.

## Minimum detectable effect

For the paired AUC lift d_j over J = 10 splits, with s^2 its split-to-split variance and the
Nadeau and Bengio correction, se_c = sqrt((1/J + n_test/n_train) s^2) and, at two-sided alpha
0.05 and power 0.8,

MDE = (t_{0.975, 9} + t_{0.80, 9}) se_c = 3.15 se_c.

The paper's confirmatory rule (lower bound above 0.01) needs 0.01 more. s^2 is estimated from 10
splits, so these are planning numbers. For inviting on the population of `baseline.py` the MDE of
the lift of att over activity + engagement is 0.030 to 0.070 AUC in the logistic model and 0.044
to 0.075 with trees across the three cut-offs. The test would therefore detect only lifts of about
0.03 to 0.07 AUC or more; what the data exclude are lifts above the upper interval bounds, 0.018
to 0.050. On the restricted population the MDE per outcome and cut-off is the last column of the
tables above. All values: `mde.json` and `results_quality_*.json`.

## Effective dimension (paper, Section 9.2)

Valko et al. (2014): d = max{i : (i-1) lambda_i <= T / log(1 + T/gamma)} over the eigenvalues of
L + gamma I. Here T is the bandit horizon, not the cut-off week.

The paper reports (real data): Observation 9.1 gives d >= 543 on the largest tree (20,400 users)
at T = 10^4 and gamma = 1, against sqrt(T) = 100; the forest has 5,183 components, and on the
largest tree n_p - n_a = 17,120 against an exact multiplicity 17,129 of eigenvalue 1. With sibling
leaves pooled (Table 17):

| graph | n | T = 10^3, gamma = 1 | T = 10^4, gamma = 1 | T = 10^4, gamma = 0.01 |
|---|---|---|---|---|
| pooled forest | 10,527 | 145 | 1,086 | 5,467 |
| pooled largest tree | 3,280 | 134 | 786 | 1,188 |
| sqrt(T) | | 31.6 | 100 | 100 |

`effective_dimension.py` computes d exactly on the unpooled graphs; these values are in
`effective_dimension.json` and are not tabulated in the paper:

| graph | n | T = 10^3, gamma = 1 | T = 10^4, gamma = 1 | T = 10^4, gamma = 0.01 |
|---|---|---|---|---|
| REP Web invite forest (5,183 trees) | 35,991 | 145 | 1,086 | 5,761 |
| its largest tree | 20,400 | 141 | 857 | 1,499 |
| rep-synth, SYNTHETIC (connected) | 10,000 | 105 | 656 | 927 |

SpectralUCB's regret scales as d sqrt(T) up to logarithmic factors, so the bound is informative
only where d < sqrt(T). At every horizon computed d is far above it: the bound is vacuous on the
forest and weak on the pooled tree. Payment is smoother on the pooled tree than a degree-matched
null (z = -28.6), and no smoothness is detected for future inviting, so the invite forest alone
does not support a spectral prior for the outcome B1 uses; whether claim edges would is untested,
since the export does not carry them.
