# Protocol

This page fixes how the benchmark questions B1 to B3 are scored on the production exports:
hypothesis, split, metric, baselines and what counts against the hypothesis. The B1 confirmatory
test is the one pre-specified in Section 5.4 of the paper (4 November 2026, amended 11 November
2026 before any export later than 2026-10-30 was drawn). The B2 and B3 items were specified on
2026-10-30. tasks/real_fanout/ is exploratory and not preregistered. This file is versioned in
git; it is not a public, timestamped registration. The synthetic runs in `tasks/` use the same
harness. Every outcome, including a null, is reported.

## B1. Does standing predict future quality?

Confirmatory test of B1 on real data, as pre-specified in Section 5.4 of the paper:

- **Cut-offs.** 2026-W46, W48, W50 and W52.
- **Outcome.** For each cut-off T, whether a user invites at least one person in the four ISO
  weeks after T (2026-W47 to W50, W49 to W52, 2026-W51 to 2027-W01, and 2026-W53 to 2027-W03).
- **Population.** Users present at T whose attestations are dated.
- **Features, models, splits and intervals.** As in Section 5.2 and tasks/real_fanout/, with
  features up to T: activity, then + engagement, then + attested profile, each with logistic
  regression and gradient-boosted trees; ten stratified 50/50 splits; 95% corrected resampled t
  intervals (Nadeau and Bengio, 2003).
- **Statistic.** The paired AUC and AP lift of the attested profile over activity and engagement.
- **Decision rule.** The question is supported if on at least three of the four cut-offs the AUC
  lift has a 95% corrected resampled t lower bound above 0.01 and the AP lift is positive;
  refuted if the upper bound of the inverse-variance pooled interval is below 0.01; inconclusive
  otherwise.

With the variance of the exploratory task, the rule fires only for true lifts of about 0.04 to
0.08 AUC (the minimum detectable effect plus the margin of 0.01).

Amendment of 11 November 2026:

- **Population.** Restricted to users who hold an attestation at T (Section 5.2).
- **Secondary outcomes and a second feature.** The fee level-up among holders and a new
  connection are added with the same statistic and rule, and standing is added as a second
  feature under test. Inviting stays the primary outcome; it is a proxy, and a verdict of
  supported would be a statement about inviting and not about quality. Detections on the three
  outcomes and two features are reported with a Holm correction.
- **Forward chaining.** The forward-chaining design of Section 5.3 is run beside the split design
  with h = 4 weeks, the length of the outcome window, which allows one pair inside the plan (fit at
  W46, test at W50). It is reported as a check on the direction of any detected lift and does not
  enter the decision rule. The pooled interval of the refuted rule treats the cut-offs as independent although their
  users overlap, so it is too narrow, and a refutation is reported with that caveat.
- **Next export.** It is to carry what this one lacks, where the platform records it: the date of
  each payment, refunds or disputes, a list of banned or revoked accounts, and last-seen weeks.
  Without at least one of these the test remains a test of proxies.

Amendment of 16 November 2026, made before any chain state after 2026-W46 was read for any REP Web
user (a pilot read public wallets that are not REP users, to set base rates and costs only):

- **Chain outcomes.** For users with an EVM wallet linked by T, outcomes from public chain state
  (Ethereum and Base) in the same four-week windows: the primary chain outcome is moving at least
  10 USD in at least one week of the window; secondary are a transaction sent after at least eight
  weeks without one before T (reactivation), and, among holders of at least 100 USD at T, ending
  the window below 10 USD (exit). These are behavioural outcomes, not quality of service.
  Retention without the reactivation condition is not tested: the wallet's own history predicts
  it at AUC near 0.9 in the pilot, leaving no room for a lift.
- **Population.** Users of the amended population with a wallet whose link week is at most T.
  Wallets linked after T are not used.
- **Baseline and statistic.** For the chain outcomes the baseline adds the wallet's own chain
  history up to T (52 weeks), since attested on-chain facts read the same chain. The statistic is
  the paired AUC and AP lift of the attested profile, and of standing, over activity, engagement
  and chain history, with the same rule and intervals.
- **Multiplicity.** Holm over six outcomes (three platform, three chain) and two features.
- **Coverage.** Activity on chains that are not read appears as inactivity. A sensitivity run
  restricts to users whose attested fee facts are all on Ethereum or Base.

Amendment of 24 November 2026: a second dataset, the Telegram mini-app sample of 2026-11-19.

This plan is written after the sample was decrypted and its schema was inventoried, and before any
outcome column was read. The data already exist, so this is a pre-analysis plan fixed before the
outcomes were opened, not a prospective registration. Before writing it we saw only the schema,
week ranges and the aggregates stated in the data owner's handoff note: the share of users active
in two or more weeks (31.0% of core, 37.9% of random) and the counts of users by the most accounts
sharing one of their wallets.

- **Data.** 49,194 users: `core`, 39,194 users in whole invite families chosen by data
  completeness, and `random`, a uniform control of 10,000. Achievements with the week of first
  grant, weekly app events, dated invite edges, and wallet state from TonAPI on 2026-11-19. The
  cut-off date falls inside 2026-W47, so W47 is incomplete and no outcome window reaches it.
- **Selection.** Core is selected on completeness and over-represents shared wallets. Every rate
  that describes the user base comes from `random`, or from core reweighted against it; raw core
  rates are not reported as base rates. Lift tests run in core with splits grouped by invite family
  (no family on both sides of a split) and are replicated in `random`.
- **Cut-offs and windows.** T = 2026-W30, W34, W38 and W42, each with the four weeks after T as the
  outcome window (the last ends at W46).
- **Features at T.** Only what is dated at or before T: achievements with grant week at most T
  (most achievements were first granted in 2025-W50 to W52, when realtime achievements launched,
  so the cut-offs lie well after that wave), app events in weeks up to T, invite edges with week up
  to T, join week, and the Telegram id rank, which does not change. The columns that summarise the
  whole history or state at export (`n_achievements`, `first_event_week`, `last_event_week`,
  `active_weeks`, `n_wallets`, wallet age, Stars, gifts, Fragment, Premium, and all TonAPI columns)
  are never features in a test over time. They enter only in a separate time-leak check, as
  REP Web's export-time profile did. Standing is computed on the invite forest as of T with seeds
  from achievements granted by T, in core only, where families are whole.
- **Outcomes, all after T and before 2026-W47.**
  1. Primary: retention, an app event in at least two of the four weeks after T, among users who
     joined by T.
  2. Secondary: reactivation, an app event in the window among users with no event in the eight
     weeks up to T.
  3. Secondary: inviter quality, for users with at least one direct invitee whose edge week is in
     the window: at least half of those invitees active in two or more of their first four weeks.
     Its windows run to T + 8, so it uses T = W30, W34 and W38.
- **Statistic and rule.** As in Section 5.2: the paired AUC and AP lift of the achievement profile,
  and of standing, over activity and engagement up to T; ten 50/50 splits stratified by label and
  grouped by family; 95% corrected resampled t intervals; the minimum detectable lift stated.
  Supported if the AUC lift lower bound exceeds 0.01 and the AP lift is positive on at least three
  of four cut-offs (two of three for inviter quality); refuted if the pooled upper bound is below
  0.01; inconclusive otherwise. Forward chaining (fit at W30, test at W38; fit at W34, test at W42)
  is reported as a check on direction. Holm over three outcomes and two features.
- **Shared wallets (B2), cross-sectional.** The label is `wallet_shared_by_max` of at least 2,
  defined only for users with a wallet. It is a state at export with no date, so it is not a test
  over time. It is called an account sharing a wallet with others; the data owner treats these
  accounts as farms, and the paper says so in those words, without calling the label observed
  fraud. Primary population `random`; core only reweighted. The question is whether achievements
  and the costly signals separate these accounts, reported as AUC with a bootstrap interval.
  Achievements granted to a wallet are counted once per wallet and appear on every account sharing
  it, which ties them to the label mechanically, so they are excluded from this test and reported
  only separately. Robustness, as the handoff note asks: thresholds 3, 5 and 10, and dropping
  users whose shared wallet is a TonAPI named entity.
- **Newcomers (B3), static.** Users who joined in the four weeks up to T: the same lift of the
  achievement profile on retention within this group, against users who joined earlier.
- **Smoothness (Section 9).** Retention after W38 on the core invite forest, with the
  degree-binned permutation test and the planted-rate power control of Section 9.
- **Not used as labels.** The wallet blacklist (four users in the sample, under k), TonAPI
  `is_scam` (one wallet) and `is_proxy`.
- **Reporting.** Aggregates of five or more users. Every result is reported, nulls included.

Addendum of 24 November 2026, later the same day. Building the tables above showed that the
cut-offs cannot carry the tests: 94% of the sample joined in 2025-Q1, weekly active users fell
from about 5,600 in 2025-Q1 to under 50 a week from 2026-Q2, and most achievements were first
granted in 2025-Q4, after that activity had ended. At T = W30 to W42 the outcomes have under 5 to
about 200 positives. To learn this, the table builder read the weekly count of active users over
all weeks; no relation between a label and a feature was read.

- **B1 on this sample is not testable as planned, and is withdrawn.** The achievement profile can
  be placed before an outcome only for the few users with an achievement before 2025-W50. The
  paper reports this as a finding about the data: a fact's first grant can trail the behaviour it
  records by quarters.
- **What stays as planned:** the cross-sectional shared-wallet test (B2) above, whose label and
  features were not read against each other.
- **Exploratory, with cut-offs chosen after seeing the activity curve:** T = 2025-W06, W10, W14 and
  W18, with four-week windows, the outcomes of the amendment, and as features only what is dated by
  T (app events, invite edges, join week) plus the Telegram id rank, which is an account-age proxy
  that does not change. They serve Section 9 (smoothness of retention on the core invite forest)
  and B3 (newcomers in the four weeks up to T). They are labelled exploratory wherever reported
  and enter no decision rule.

Note of 24 November 2026, evening, on the addendum above. The reading of `granted_week` in the
addendum (first grants after the cohort's activity, a lag of quarters) is unverified and is
withdrawn as a finding. The achievement types were introduced one at a time from 2025-W25 to
2025-W51, and in each type with at least 100 grants 29% to 91% of them fall in the type's first week, so the grant week
may record the type's introduction rather than the behaviour. The withdrawal of B1 over time on
this sample is provisional: once the operator states what `granted_week` records, B1 is planned
again in a dated amendment, before any new outcome read.

Amendment of 24 November 2026: B1 on public rating networks, written before either dataset was
downloaded or read in this project.

- **Data.** The Bitcoin OTC and Bitcoin Alpha who-trusts-whom networks (SNAP): signed ratings from
  -10 to +10 between accounts, each with a timestamp. They are public and anyone can rerun the test.
- **Cut-offs and windows.** For each network, T at the 50th, 60th, 70th and 80th percentiles of
  rating time; the outcome window is the 180 days after T.
- **Population.** Accounts that received at least one rating by T and receive at least one rating
  in the window.
- **Outcomes.** Primary: the account receives a negative rating in the window. Secondary: it
  receives a rating of -5 or lower.
- **Features at T, from ratings up to T only.** History baseline: ratings given and received, weeks
  with a rating, days since the first rating, the mean rating received, and the share of negative
  ratings received. Standing: PageRank with damping 0.85 on the graph of positive ratings up to T,
  weighted by the rating, and the same with teleport restricted to accounts rated positively by at
  least three distinct raters by T (a seed set chosen by a costly fact, as in R1).
- **Statistic and rule.** As in Section 5.2: the paired AUC and AP lift of each standing feature
  over the history baseline, ten 50/50 splits stratified by label, 95% corrected resampled t
  intervals, the minimum detectable lift stated, logistic regression and gradient-boosted trees.
  Supported on a network if the AUC lift lower bound exceeds 0.01 and the AP lift is positive at
  three of four cut-offs; refuted if the pooled upper bound is below 0.01; inconclusive otherwise.
  Forward chaining (fit at the 50th, test at the 70th percentile; fit at the 60th, test at the 80th)
  is reported as a check on direction. Holm over two networks, two outcomes and two features.

Amendment of 24 November 2026, later: two simulation checks for B2, written before either was run.

- **R1 on standing itself.** A new registered mechanism, standing with conserved transport whose seed
  mass counts only principals with attested mass of at least 2 (an upper-bucket payment, price
  10c), the rule already tested as a TrustRank seed rule. It runs through the plug-in scorecard with
  the black-box attacker, 20 seeds, in the forest world and on the synthetic graph, on the same seeds
  as the published rows. Reported: r* at p = 0.1 and tau = 2 (best goal, choice inside the bootstrap),
  r* per admitted fact (r* / 10), the share of honest newcomers not listed, B1 AUC and B3. R1 holds
  on standing in a world if the paired ratio of r* (with the rule over plain standing) has a 95%
  bootstrap lower bound above 1; it reverses if the upper bound is below 1; otherwise inconclusive.
- **The price of losing standing.** Post-processing of the stored build-then-milk runs (20 seeds,
  forest world), no new simulation. A ring that served honestly for h rounds earns a margin e per
  honest selection if it keeps serving. Defecting forgoes that stream for the 40 rounds after
  defection, so with the acquisition cost sunk, defection pays only if x E[N_fraud] exceeds
  e s_h 40 plus the wash spend of the fraud phase, where s_h is the ring's honest selections per round
  over its last five honest rounds. Reported: the break-even value per fraud, in units of c, for e in
  {0.01c, 0.1c, c}, h in {20, 50}, at p = 0.1 and tau in {0, 2, 10}, under standing, the review score
  and the Beta reputation, with 95% bootstrap intervals over seeds. The margin e is a stated price,
  not a measurement.

Data. `invite_week` is on every REP Web invite edge. Attestation weeks (`earned_week`) exist only
for the 8,791 Telegram-linked users, which is why the population is the dated users, and they
record the week in which the platform recorded a fact, not the week of the behaviour. The released
node file carries a snapshot at export time, which leaks after any T. Weekly fee and volume
buckets are not in the export, and it has no label of quality.

## B2. Robustness against adaptive attackers: cost of acquiring standing

- **Hypothesis.** When the teleport distribution is supported only on nodes with attested claims,
  the spend a coalition needs to lift a target is governed by its attack edges g (edges from the
  honest region into the coalition) and by the price of the claims it buys, and does not depend on
  coalition size.
- **Measure.** Required spend for a target to reach the top 1% for an intent, against g in
  {0, 1, 5, 20, 100}, crossed with coalition size m and budget. 50 targets drawn across
  percentiles; median and IQR over seeds. Spend is `spend_floor_usd`: a lower bound on outlay,
  not net cost.
- **Rankers.** Raw PageRank, PPR with teleport proportional to attested tiers, PPR with teleport
  proportional to the provable USD floor; baseline TrustRank with randomly chosen seeds.
- **Burn grid.** Realised extraction over acquisition cost on a grid of (p, tau, x), where p is
  per-interaction detection probability, tau the revocation delay and x the per-interaction
  exposure, with the closed-form boundary of Section 7.1 of the paper, x(1/p + beta tau) = C at
  interaction rate beta, overlaid. Disagreements with the closed form are labelled.
- **Decision rule.** The hypothesis is supported if, at each of at least 4 of 5 values of g, the
  median cheapest-attack cost rises with the price of a claim co-issued with an honest agent and
  changes by at most one grid step across coalition sizes m; it is refuted if, at some g <= 20, the
  cost falls to that of the same attack under raw PageRank, or rises with m but not with the
  co-issued claim price.
- **Scope.** Acquisition cost is not the answer to B2: an attack is deterred only when its
  expected profit is negative (Section 7 of the paper). The export contains no observed fraud,
  refund or revocation, so attack profit is scored in simulation until an export carries them.

## B3. How fast are better newcomers discovered?

- **Hypothesis.** Because fit is computed per intent from attested claims, a newcomer whose claims
  match the intent can rank above incumbents with more but less relevant history.
- **Newcomers.** The last 10% of users by `join_week`. The REP Web export dates invited users by
  their `invite_week` and has no join date for users without an inviter.
- **Metrics.** Precision@k, and the newcomer minus established gap in precision@k.
- **Against the hypothesis.** A newcomer minus established gap that is no better under the
  attested-claim ranker than under the graph baselines.
- **Scope.** This is a static ranking check. The paper's B3 results (Section 8: discovery under
  selection, lock-in and the price of exploration) are simulation, since the export has no
  interactions.
