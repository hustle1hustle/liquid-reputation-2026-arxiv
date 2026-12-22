# Open problems

The open problems of the paper (arXiv version `paper-short/liquid-reputation-main.pdf`, supplement
`paper-short/liquid-reputation-supp.pdf`): exposure on a graph under k-anonymous cohort feedback (OP2,
supplement Problem S6.2, Section S6.4) and
the price of the cut (OP1, end of supplement S3.2, with Lemma E.4, supplement Lemma S7.4). OP2 has two
components, stated separately in supplement Appendix S12.5: OP2-N, spectral exposure for newcomers
with individual feedback, and OP2-C, matching under cohort-only feedback in the background model.
Supplement Sections S6.1 to S6.3 give what the real invite forest supports and how a cohort average is
observed. Cite a problem as OP1 or OP2, and a paper statement by its number, as listed in
[CLAIMS.md](CLAIMS.md).

| problem | benchmark question | paper | code and data |
|---|---|---|---|
| OP1. The price of the cut | B2, robustness against adaptive attackers | supplement S3.2 (end), Lemma E.4 (supplement Lemma S7.4), supplement Table S49 | [tasks/manipulation_cost/](tasks/manipulation_cost/) (free endorsement edges, synthetic) |
| OP2. Exposure on a graph under k-anonymous cohort feedback | B3, discovery of better newcomers, under the data release rule | supplement Problem S6.2 (S6.4), Appendix S12.5, Tables S17, S23 and S45 | effective dimension on the real forest: [tasks/real_fanout/](tasks/real_fanout/) (`effective_dimension.py`) |

Notation, as in the paper (Section 2 and Appendix E.1). P is the row-stochastic transition matrix, q
the perspective, alpha in (0, 1) the damping, and the standing is the fixed point
r = (1 - alpha) q + alpha P^T r. A coalition is a set S of agents controlled by one attacker.

## OP1. The price of the cut

**Known part.** The cut bound (Lemma E.4, a standard PageRank fact): for every S,

    r(S) <= q(S) + (alpha / (1 - alpha)) * sum over u outside S, v in S of r(u) P(u, v)

so the standing a coalition holds is at most its seed mass plus a multiple of the rank-weighted
cut into it. Fanout-normalized delegation (Lemma E.6, bounded delegation amplification) acts before it: it limits how much seed mass a
delegation tree derives from one fact. Neither bound prices the seed, which can be bought
(Section 2).

**Problem.** In the claim hypergraph every attack edge is a claim co-issued with an honest agent.
Determine the minimum cost of lifting a target into the top 1% when each co-issued claim has its
own price, as a function of the honest score distribution.

**Falsifier.** Gain per unit spend that is not monotone in the rank-weighted cut, across graphs of
matched size and degree sequence, would show the cut to be the wrong quantity.

**Check.** In the paper's harness (simulation seeded by real data, supplement Table S49, Appendix
S14) an attack edge is free, and with 100 free attack edges the borrowed honest mass alone carries
the target at cost 0. Charging a flat price pi per attack edge removes this: once pi >= c/10, with c
the price of the cheapest seed-bearing fact, the cost to the top 1% rises to the no-edge value 2.2c
(an upper bound, since the number of edges is restricted to a grid). The synthetic harness in
tasks/manipulation_cost/ sweeps attack edges and spend with free endorsement edges, a
simplification of the claim operator; its results are in that task's README and are not in the
paper.

## What the real forest supports (supplement Sections S6.1 and S6.2)

Spectral bandits (Valko et al., 2014; Kocak et al., 2014) bound regret by the effective dimension
d of the graph, d = max{i : (i - 1) lambda_i <= T / log(1 + T/gamma)} over the eigenvalues of
L + gamma I, and the bound is informative only where d < sqrt(T). They also assume a reward that
is smooth on the graph. All results in this section are real data unless marked.

- Smoothness, signal by signal (supplement Table S15, Section S6.1). On the largest tree with sibling leaves
  pooled (3,280 nodes) payment is smoother than a degree-matched null: Rayleigh ratio of the
  centred signal 0.461 against 1.442 under 500 permutations within degree bins (z = -28.6), with
  44% of the centred observed signal's energy in the 50 smoothest eigenvectors. That share
  describes a realized signal, not a mean service quality, and fixes no regret rate: the residual
  outside the retained modes is fixed in T, and what it costs depends on where the best arm lies
  (supplement, full-basis reference on a small tree). Trading volume behaves alike;
  the attestation levels are smooth on the pooled tree only.
- For future inviting the indicator is smoother than its degree profile at two of three cut-offs
  on the pooled tree (z = -4.0, -3.2 and -0.5) and not on the unpooled tree; on the whole forest
  its Dirichlet ratio is 29.42 against a degree-binned null of 29.32 (z = +0.46); at most 4.5% of
  its energy lies in the 50 smoothest eigenvectors. The indicator has 78 to 171 positives in the
  tree, and a planted-rate control (supplement Table S20, Appendix S12) shows that the test has
  little power: the data neither confirm nor exclude comparable smoothness, and exclude only a
  strong confinement of inviters to a quarter of the tree or less. Payment-like signals are
  measurably smooth; for sparse outcomes such as inviting this graph and this sample size cannot
  say.
- The obstruction (Observation S6.1, which combines one zero eigenvalue per component with the
  bound of Faria (1985) on the multiplicity of eigenvalue 1):
  d >= min(n_c + n_p - n_a, 1 + floor(B_T / (1 + gamma))), with
  n_c components, n_p pendant vertices, n_a vertices adjacent to a pendant vertex and
  B_T = T / log(1 + T/gamma). The forest has 5,183 components; on the largest tree
  n_p - n_a = 17,120, against an exact multiplicity 17,129 of eigenvalue 1. At T = 10^4 and
  gamma = 1 the observation gives d >= 543 on the largest tree, against sqrt(T) = 100.
- With sibling leaves pooled, d still exceeds sqrt(T) by a factor of at least 3 at every horizon
  computed (supplement Table S51): the O~(d sqrt(T)) bound is vacuous on the forest and weak on
  the pooled tree.
- Hypothetical structure (supplement Table S16; not measurements of claim edges). Joining every
  sibling pair leaves d = 575 (685 under pair weight 1/size). About ten random cross edges per
  node bring d to 89, a nearest-neighbour graph on attested attributes with 20 neighbours to 92.
  The requirement grows with the horizon: the tree with ten random edges per node has d = 547 at
  T = 10^5 against sqrt(T) = 316.
- A simulated Bernoulli bandit on the pooled tree, with graded or rare-target rewards that are
  smooth on the graph by construction, gives SpectralUCB with 50 eigenvectors pseudo-regret 827
  and 456 at T = 10^4, against 2,397 and 4,000 for LinUCB on structural features and 4,562 and
  3,981 for UCB1 (supplement Table S21, Appendix S12.2). This shows what a graph learner gains
  when the assumption holds.

Claim edges are not in the export, so whether they give a small d is open, and whether the
success of an interaction is smooth on a claim graph cannot be tested without an outcome per
interaction.

## How a cohort average is observed (supplement Section S6.3)

Outcomes may leave the platform only as statistics of cohorts of at least k agents (Sweeney,
2002). Two models have to be kept apart.

- Background model. Every member of the cohort produces a fresh outcome in the round, and the
  release is their average; it does not depend on the exposed agent's outcome.
- Exposure model. The platform publishes, per cohort, the running mean and count of the outcomes
  of its members' exposures. The released mean is exposure-weighted, set by the learner's policy,
  and not the cohort average.

In the exposure model three leaks follow: differencing in time (a cohort's mean and count before
and after one exposure give that outcome exactly, whatever k is), differencing across cohorts
(Dinur and Nissim, 2003), and exposure concentration. The floor k bounds the number of agents in a
cohort, not the number of outcomes between two releases.

## OP2. Exposure on a graph under k-anonymous cohort feedback

**Problem (Problem S6.2).** Fix an intent. Arms are N agents with unknown quality mu in [0,1]^N,
smooth on the claim graph: mu^T (L + gamma I) mu <= C^2. A family of cohorts S_1, ..., S_J, each
of size at least k, with incidence matrix H, is declared in advance. At each round the learner
exposes an arm and an outcome occurs that the learner does not see. Exposure model (primary): the
platform publishes the sum and count of the outcomes of a cohort's exposures only when the
publication covers at least k_d <= k distinct agents of the cohort and at least m exposures, and
the publication is visible D rounds later. Background model (variant): the learner observes an
average of fresh outcomes of all members of a declared cohort containing the arm, with Gaussian
noise whose law does not depend on mu. In the dynamic version agents arrive, a newcomer being an
arm not yet played. Characterize the minimax regret R_T(eta) as a function of T, d, k, k_d, m, D
and the geometry of the cohort family (in the background model, the constant kappa of Proposition
S6.3), with a separate newcomer term in the dynamic version, over the policies under which, for a
stated prior on the admissible mu, a third party that knows the policy and sees only the
publications has root mean squared error at least eta on the mean of the best agent. The regret is
worst case and the constraint is an average over the prior, a weaker protection than the regret
guarantee.

The problem is posed in the effective dimension d although Section S6.2 finds d small on no graph
the paper has.

**Known, background model.** With individual feedback SpectralUCB attains O~(d sqrt(T)) and
Hanawal et al. (2015) prove a lower bound of order sqrt(dT). With cohort feedback over the box
[0,1]^N, with the smoothness constraint dropped, there is a dichotomy. A family is
differencing-safe if no individual mean is a fixed linear combination of releases; the k floor
does not imply it, since cohorts R + {a} and R + {b} release mu_a - mu_b exactly (Dinur and
Nissim, 2003). If some difference e_a - e_b is outside the row space of the incidence matrix,
every algorithm has regret Omega(T) on some instance; if every difference is inside, the family is
not differencing-safe. With full row space the protocol is a finite linear partial-monitoring game
(Kirschner et al., 2020), globally but, for cohorts of at least two members, not locally
observable, which gives an upper bound O~(T^{2/3}) on the box after rescaling, with constants that
depend on N. Proposition S6.3 makes the constant explicit for explore-then-commit:
R_T <= 3 (4 J sigma^2 kappa^2 log(NT))^{1/3} T^{2/3} + J + 1, with J the number of distinct cohorts
used, sigma the sub-Gaussian noise level and kappa the largest least-norm coefficient with which a
difference e_a - e_b is written in released cohort means.

**Evidence, background model (synthetic, supplement Table S45).** With N = 30 arms over 20 seeds,
explore-then-commit on releases from 2N random cohorts of size k in {3, 5} has log-log regret
slopes 0.64 to 0.67 for T from 10^3 to 10^5, against 0.63 with individual feedback, and exposes
every arm; disjoint blocks, which are differencing-safe, give slopes of 0.97. This illustrates the
dichotomy and is no evidence for a rate, since explore-then-commit has slope 2/3 by design.

**What changes in the exposure model (synthetic, supplement Table S17).** The dichotomy does not
carry over. On a partition a learner that knows its own exposures has individual feedback at
m = 1 and attains the regret of the individual-feedback learner, so a differencing-safe family with
sublinear individual-level regret exists in this model. Privacy against an observer who knows the
exposures is not available at m = 1; privacy against a third party who sees only the releases is a
property of the cohort family and of how concentrated the exposure is, not of k. With N = 100,
k = 5 and T = 10^5 over 20 seeds, UCB has regret 2,040 on the overlapping family and on the
partition at m = 1; at m = 20 on the partition it has linear regret (25,716), and holding one agent
per refresh avoids this at a cost of 6% (m = 5) to 26% (m = 20). A third party's error on
individual means is 0.039 to 0.093 on the overlapping family and 0.272 to 0.396 on the partition,
where the prior alone gives 0.289. The release rule of the problem, with k_d distinct agents per
publication, was simulated (supplement S6.4, Table S23): it does not take individual feedback away
from a learner that designs its publication windows (regret 1.4 to 1.5 times the
individual-feedback regret at k_d = 2, 1.8 to 2.6 times at k_d = 5 and 2.7 to 4.1 times at
k_d = 10, for N = 100, k = 5, T = 10^5), UCB on the partition has linear regret from k_d = 2 on
(25,857 against 2,041), and under the designed learner a third party who sees only the
publications has an error of 0.007 to 0.12 on the top tenth of agents, against 0.45 from the prior.

**Open questions (supplement Section S6.4).**

1. The problem above in the exposure model: the frontier between regret and the third party's
   error eta, in T, d, k, k_d, m and D. Aggregated, anonymous and delayed feedback is studied
   without a graph by Pike-Burke et al. (2018).
2. Leader privacy. For a third party who sees only publications from a partition, one case is
   immediate: the published mean of the cohort that contains the best arm is exposure-weighted, so
   in expectation it lies within R_T / n_j of the best mean, with sampling noise of order
   1/sqrt(n_j) on top. Low regret reveals the leader's mean at rate 1/sqrt(T) and hides only which
   member it is. Open: the frontier at fixed T between regret and that error, and whether a release
   rule can hide which member of the cohort is the leader; a learner that concentrates on the
   leader triggers no publication under a k_d-distinct rule, and that case is open.
3. For the background model, a lower bound of order T^{2/3} on the box for every cohort family
   with full row space and cohorts of at least two members, which with Proposition S6.3 would make
   T^{2/3} the minimax rate there. Falsifier: a learner with regret o(T^{2/3}) uniformly on the box
   for one such family.
4. A measurement and not a conjecture: on a claim graph with d < sqrt(T), among the structures of
   supplement Table S16, are interaction outcomes smoother than a degree-matched null? If they are
   not, the graph term buys nothing over independent arms.

**Falsifier for OP2-N (supplement Appendix S12.5).** On a claim graph, the effective dimension of
the component that carries the evaluator's perspective exceeds sqrt(T) at practical horizons, or
grows linearly in the number of sybils behind a fixed number of attack claims under every
restriction based on standing.

## References

- I. Dinur and K. Nissim. Revealing information while preserving privacy. PODS, 2003.
- I. Faria. Permanental roots and the star degree of a graph. Linear Algebra and its Applications,
  1985.
- M. K. Hanawal, V. Saligrama, M. Valko and R. Munos. Cheap bandits. ICML, 2015.
- J. Kirschner, T. Lattimore and A. Krause. Information directed sampling for linear partial
  monitoring. COLT, 2020.
- T. Kocak, M. Valko, R. Munos and S. Agrawal. Spectral Thompson sampling. AAAI, 2014.
- C. Pike-Burke, S. Agrawal, C. Szepesvari and S. Grunewalder. Bandits with delayed, aggregated
  anonymous feedback. ICML, 2018.
- L. Sweeney. k-anonymity: a model for protecting privacy. International Journal of Uncertainty,
  Fuzziness and Knowledge-Based Systems, 2002.
- M. Valko, R. Munos, B. Kveton and T. Kocak. Spectral bandits for smooth graph functions. ICML,
  2014.
