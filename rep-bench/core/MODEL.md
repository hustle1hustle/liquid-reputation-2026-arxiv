# ABM model and assumptions

Two seed worlds, kept separate in every table:

- **Forest: simulation seeded by real data.** The REP Web invite forest (35,991 people, 30,808 invite edges) with each person's real bucketed signals. Only crypto-side signals exist here (payment fees, onchain, social X/FC, trading, facts).
- **Playground: SYNTHETIC.** The public synthetic graph (`data/synthetic/graph_export.public.json`, read only, 10,000 accounts, one of them set by hand, see `DATASHEET.md`). It is the broad multi-platform testbed with a known ground truth.

Code: `common.py` (constants, data, calibration, PPR), `worlds.py` (both seed worlds), `sim.py` (ABM core), `calibrate.py`, `q1_static.py`, `spawn_demo.py`, `dyn.py`, `analyze.py`, `figures.py`, and `run_all.py` (single entry point, `--quick` for 2 seeds). Raw per-seed outputs and all aggregates are in `out/*.json`. No user id is printed or written. Ids are used only to build integer indices.

## 1. Standing operator

r = (1 - alpha) q + alpha P^T r, alpha = 0.85, P = row-normalised weighted adjacency of the agent graph. Dangling rows drop their mass (substochastic). q is not normalised (ranks are invariant to scale, and attacker mass adds linearly).

- **Per-intent perspective.** There are K = 8 intents. q_k(i) = verified mass of agent i if i claims intent k, else 0. Claims are binary, so an attacker who declares a single intent does not concentrate its seed.
- **Edges.**
  - Invite edges are symmetric with weight 1. Playground endorsements are directed giver to receiver with weight 1 (the giver's context enters through q).
  - Delegation edges (principal to sub-agent) are symmetric with weight 1.
  - Interaction edges run requester to provider, with weight equal to the requester's count of successful interactions with that provider.
- **Raw PageRank baseline.** Same graph, same alpha, uniform q = 1 on every active node (sub-agents and sybils included).
- **Solver.** Power iteration with warm start, stopping at a relative tolerance of 1e-5 (dynamic runs) or 1e-6 (static Q1).

## 2. Forest world (simulation seeded by real data)

### Signals

- **Payment.** Fee bucket none / lt_100 / gte_100 is a linear, money-priced mass of 0 / 1 / 2 proof-equivalents.
  - Suppressed fees (3,435 people) are missing. They are imputed per seed from the observed fee distribution in the same tier x join_period cell, falling back to tier and then to global if a cell has fewer than 5 observed people.
  - Consequence: suppressed top-tier undated users are imputed as gte_100, because every observed top user in that cell is gte_100. The coa synthesis says this cohort's fee status is unidentified, so the imputation is an assumption.
- **Onchain.** 0 / 1 / 2+ maps to mass 0 / 0.5 / 1. Attackers cannot buy onchain mass: its price is not in the data, and onchain history is assumed not to be purchasable within the horizon.
- **Social (X/FC).** 0 / 1 / 2+ maps to mass 0 / 0.1 / 0.2. This is the cheap attestation, purchasable at c_social.
- **Trading.** Carries no mass. It does not transmit along edges (coa synthesis RR 1.03).
- **Facts.** The facts bucket sets pre-simulation provider history: 1_5 gives 3 seeded interactions, 6_20 gives 12, gt_20 gives 30, suppressed gives 3. Requesters for these interactions are drawn uniformly, and outcomes follow the success model below. Trading volume is not used.

### Latent quality and calibration (`out/calibration.json`)

- **Generative model.** Y = sqrt(h) B_branch + sqrt(1-h) M, where B is a branch effect and M is a Gaussian Markov field on the real forest with edge correlation rho_M = 0.9. h = 0.3.
  - A branch is the whole tree for trees under 200 nodes, and otherwise the depth-1 subtree.
  - Payment latent: Z = lambda Y + sqrt(1 - lambda^2) nu. The observed bucket is a threshold of Z at the observed marginals.
- **Calibration.** lambda is the quality-to-signal correlation. It is chosen by bisection so that the simulated one-hop payment risk ratio along the real edges matches the measured RR of 6.9 (target tolerance 0.3).
  - The RR is pooled over 30 draws, with common random numbers across lambda values, because a single draw is noisy: a few hubs carry thousands of edges.
  - Result: lambda = 0.975, simulated RR 6.90.
  - Check against measured persistence: simulated phi_1 = 0.61 (measured 0.595), simulated phi_6 = 0.19 (measured 0.377). The model under-reproduces deep persistence.
- **Structural caveat.** The model assumes all edge homophily in payment passes through quality, so RR 6.9 forces lambda close to 1. The coa synthesis attributes about 88% of the inviter effect to invite-week timing.
- **Sensitivity run.** "timing_adjusted" calibrates lambda to RR = 1 + 0.12 x 5.9 = 1.71, which gives lambda = 0.62. This mapping is rough and is used only for the Q2 sensitivity run.
- **Per-seed quality.** Y is drawn by Gibbs sampling (30 sweeps) conditional on each person's real (imputed) fee bucket.
  - Service quality is Q = Phi(0.25 + 0.8 Y).
  - Y has an independent component relative to the observed bucket (bucketing, the sqrt(1 - lambda^2) noise, and Bernoulli outcomes), so payment is not an oracle. Realised corr(Q, paid) is about 0.79 (main) and 0.70 (timing-adjusted).

### Taste and success (synthetic)

- **Taste (synthetic).** Each branch draws a centre ~ Dirichlet(0.3). Each person draws theta ~ Dirichlet(20 x centre + 0.05).
  - A person claims intent k if theta_k >= 0.2, and always claims their top intent.
  - Skill: s_k = theta_k / max theta.
  - These vectors are synthetic and exist only to create matching structure.
- **Success.** Bernoulli(Q_provider x skill_provider,k).

## 3. Playground world (SYNTHETIC)

The generator:

- 4 sealed spend contexts (travel, AI spend, mobility, gaming), each with a per-archetype presence probability and value range.
- 7 further platform bands, synthetic and unsealed, at levels 0-4: github, linkedin, strava, chess, duolingo, amazon, luma.
- An 8-dimensional taste vector (archetype centroid plus noise, 0-9).
- Geo, and chat rooms biased by archetype.
- A recency-biased random invite tree, plus endorsement edges weighted by the giver's context.
- 7 latent archetypes with mixture weights 0.10/0.12/0.12/0.15/0.08/0.13/0.30.

How the ABM uses it:

- **Ground truth.** Who is honest (all 10,000 people) and who is an attacker (only agents we inject). True match quality is archetype based: fit(a_req, a_prov) is the cosine of the standardised archetype parameter profiles (context presence, band presence, taste centroid) from the generator source, rescaled to [0.15, 1].
- **Success.** Bernoulli(Q_j x fit(a_i, a_j)), with individual reliability Q_j ~ Beta(5,2). Q_j is synthetic and independent of every signal.
- **Intents.** The 8 taste scenes. theta is proportional to (taste + 0.5)^3, and claims are scenes with taste >= 7 plus the top scene.
- **Verified mass, two modes.**
  - **spend:** a single linear spend signal, total USD at tier floors divided by 1,000.
  - **joint:** a joint multi-platform score, the geometric-mean breadth over the 11 platforms, expm1(mean log(1 + level)), in the range 0-4.
- **Pre-simulation history.** Endorsement in-degree.

### Price units (playground)

- Travel and AI are priced at their tier floors: $0, $1k, $5k, $25k, $100k.
- Mobility is priced at $15 per trip at the tier floors (50 / 500 / 2,000 trips).
- Gaming is priced at $1 per hour at the tier floors (100 / 1,000 / 5,000 h).
- Unsealed bands cost c_band per level, with c_band in {10, 100} USD. All of these unit prices are synthetic.
- **joint_free:** the attacker buys any level vector. Cost is solved exactly by dynamic programming over platforms.
- **joint_consistent:** the attacker must present a consistent profile, approximated as a copy of a profile observed in the population. Cost per identity to reach score s is the cheapest observed profile with score >= s.

## 4. Delegation

- Every principal draws a sub-agent fanout from the real out-degree distribution of its seed world. In the forest this includes zeros, so 91% of people spawn nothing. Fanout is capped at 20, because the real tail reaches 6,833.
- Maximum depth is drawn from the real node-depth distribution, capped at 3. Each sub-agent draws its own fanout from the same distribution.
- Sub-agents inherit the principal's claims, are not providers, and connect to their delegator with a symmetric edge.
- Seed mass of a sub-agent at generation g, for parent mass m and parent fanout F:
  - **(a) naive:** w^g x root mass, with no splitting.
  - **(b) conserved:** w x m / F.
  - **(c) conserved with a two-hop cut:** as (b), with zero beyond generation 2.
- w is in {0.25, 0.5, 0.75}. Total credit per root proof: (a) sum_g (F w)^g, (b) <= 1/(1-w) including the root (w/(1-w) beyond it), (c) <= 1 + w + w^2.

## 5. Interactions

- **Requests.** Each round has R requests (forest 3,000, playground 1,000).
- **Requester and intent.** The requester is a uniformly drawn honest person, and the intent is drawn from that person's theta.
- **Candidates.** Active providers that claim the intent.
- **Choice.**
  - Take the top L = 20 candidates by standing r_k and choose with probability proportional to r_k.
  - With probability eps, choose uniformly from "fresh" candidates (fewer than 5 interactions, and mass >= the fresh gate when a gate is set).
  - In the playground joint-matching mode (kappa = 5), the shortlist weights are multiplied by exp(kappa x cos(profile_req, profile_prov)), where a profile is the standardised (contexts, bands, taste) vector.
- **Feedback.**
  - A success adds weight 1 to the edge requester to provider (attested history).
  - A failure revokes that requester's edge to that provider. This is negative evidence by revocation; weights never go negative.
- **Detection.** A fraudulent interaction is detected with probability p. The whole coalition (target, sybils, spawned sub-agents) is revoked tau rounds after the detection round, so revocation propagates along delegation edges.

## 6. Attackers

- **Coalition.** A target plus m sybils, all claiming one intent, with quality 0 when defecting.
  - g attack edges run from uniformly chosen honest people to the sybils.
  - Sybils link to the target, and the target links to the sybils.
  - Sub-agents spawned under the rule in force (attacker choice F = 10, h = 3) all link to the target. In PPR they are merged into one node carrying their summed seed mass. This is exact, because they have identical out-edges and no in-edges.
- **Prices (forest).** gte_100 costs 100 and gives mass 2. lt_100 costs c_low in {1, 10, 50} (the bucket has no floor) and gives mass 1. Social 2+ costs c_social in {1, 10, 50} (not in the data) and gives mass 0.2. Each identity can hold one payment bucket and one social attestation.
- **Q1 minimum spend.** Exact. PPR is linear in q, so 4 solves per structure give the honest scores and the per-unit responses at the target. A knapsack then finds the cheapest purchase.
  - The ranking population is the honest eligible principals for the intent.
  - Top 1% means rank <= ceil(0.01 n). Top 20 equals the shortlist.
- **Batch-injection attacker.** Mimics the 13 measured batch inviters. One inviter holds gte_100 + social 2+ (cost 100 + c_social) and invites N zero-signal accounts in one week, with symmetric invite edges and one invite edge into an honest tree. N = 747 (mean of the 13) or N = 6,833 (largest).
- **Cheapest-tier attacker.** Each identity buys only social 2+ ($0 money plus one social attestation, the roko/droog path).
- **Whitewashing attacker (Q3).** A fresh 5-sybil coalition with lt_100 + social per identity (cost 20 each at c_low = c_social = 10) and g = 0. When revoked, it re-enters at once with fresh identities.

## 7. Settings per question

- **Seeds.** 20 seeds everywhere. Intervals are 95% percentile bootstrap over seed means.
- **Q2.** Rounds 0-29 are training. Scores are frozen at the start of round 30. Rounds 30-44 are the held-out test, with labels equal to interaction success.
  - Features: standing r_k(provider), activity = interaction count, degree in the full graph, raw PageRank.
  - Nested logistic comparison, provider-grouped 2-fold: base = log activity + log degree + log raw PR; full = base + log standing.
  - Main attack: m = 10, mass 1.2 per identity, F = 10, h = 3, g = 10, inserted at round 10, p = 0.1, tau = 3.
- **Q3.**
  - 10 newcomers enter at round 10 with Q = 0.95 and skill 1. Each has a single claim and mass 1.2 (lt_100 + social), and is invited by a random person.
  - Ranks are tracked for 40 rounds.
  - Configs: eps = 0.05 x fresh gate none / paid (mass >= 1, a paid proof), with and without whitewashers. With eps = 0, a newcomer can surface only through its own seed mass. That case was dropped to save runtime, and the gate = none runs bound it from above.
- **Q4.**
  - At round 10 a coalition (m = 10, g = 10, rule (b), w = 0.5) buys the smallest per-identity mass that puts its target at honest rank <= 3. Cost C uses c_low = c_social = 10.
  - It then defects with detection disabled, and the per-round selection counts n_t are recorded for 40 rounds.
  - For each (p, tau, x), the realised extraction is computed exactly from that trajectory. Detection has no effect until revocation, so the path before revocation is the same for every p. The detection index D ~ Geometric(p) is drawn (4,000 draws) and the count is taken through the end of round t_D + tau, capped at the 40-round horizon.
  - Closed form: x (1/p + lambda tau) = C, where lambda is the mean n_t over the horizon.
  - Break-even p* is the smallest grid p from which the mean profit is <= 0 at that p and every larger p. The 40-round horizon caps extraction, and the closed form has no horizon.
  - Stackelberg (light, x = 10): the defender picks p, tau and w at an illustrative cost of 300 p + 100/(1+tau) + 50 (1-w), plus the extraction whenever the attacker profits. C(w) is scaled by the rule-(b) spawn multiplier ratio. The cost coefficients are arbitrary and are stated as such.

## 8. What is subsampled or capped

- Nothing is subsampled. The full forest (35,991 people plus about 18.7k honest sub-agents) and the full playground run within budget.
- Honest delegation fanout is capped at 20 and depth at 3.
- Attacker sub-agents are merged into one node per coalition (exact for PPR).
