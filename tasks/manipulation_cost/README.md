# Task (B2): cost of manipulation, synthetic harness check

Status: synthetic harness check, not used in the paper. The paper answers benchmark question B2
(robustness against adaptive attackers) in Section 6 (cost of acquiring standing) and Section 7
(attack profit under acquire, exploit and exit). Every number below is synthetic, in grid units on
rep-synth, and none of it shows that an attack is unprofitable.

**Question.** What does it cost a coalition to lift a target into the top of a ranking, as a
function of how many honest accounts it can get to endorse it?

**Formal target.** Minimum `spend_floor_usd` for a target to reach the top 1% of honest accounts,
against the number of attack edges g (honest accounts that endorse the coalition), per ranker.

## Part 1: attack-edge sweep (`baseline.py`)

**Setup.** Endorsement graph of rep-synth v0.1.0 (10,000 accounts, 9,000 endorse edges), oracle
tiers. A coalition of m sybils joins: each endorses the target and up to 10 other sybils, the
target endorses every sybil back. Then g honest accounts, drawn uniformly once per (target, g,
seed) and reused for every m, endorse the sybils (one edge each). Every sybil holds one travel
claim at the same tier k.

- Grid: g in {0, 1, 5, 20, 100}, m in {1, 3, 10, 30, 100}, k in {0, 1, 2, 3, 4}. Budget is
  m times the spend floor of k; `results.json` also gives the share of targets reached within
  each budget in {$0, $50, $500, $1k, $5k, $25k, $100k, $500k, $2.5M}.
- 50 targets per seed, one per rank stratum of raw PageRank, excluding accounts already in the top
  1% under any ranker. 10 seeds. Median and IQR over the 500 (target, seed) pairs.
- What the number is. The reported "spend" is the cheapest cell of this grid for one fixed sybil
  topology, in `spend_floor_usd` units. Because the attacker is restricted to the grid and the
  topology, it over-states the model's minimum attack cost; because `spend_floor_usd` under-states
  outlay, it is not a bound in either direction. Read the dollar figures as grid positions on a
  synthetic generator.
- Scope. Attack edges here are free endorsements, so the price of a claim co-issued with an honest
  agent (OP1 of the paper, end of Section 6.2) is not varied here; the paper's harness charges a
  flat price per attack edge (Table 8). The axiom-faithful ranker is defined in this repository
  (below); the paper does not use it.
- Spend counts only the sybils' claims. It excludes claims the target already holds.
- Control (`*_ctrl` in `results.json`): the same attacks with the target's own claims zeroed, so
  only coalition and attack-edge mass can lift it.
- `spend_floor_usd`: lower bound on outlay, not net cost; value consumed and resale are not
  subtracted. Tier prices: one ladder, [tasks/TIERS.md](../TIERS.md) (tier 1 at a stylised $50).

| ranker | mint (teleport) | edges |
|---|---|---|
| `raw_pagerank` | uniform: every account mints, sybils included | transport |
| `verified_context` | proportional to the sum of attested tiers | transport only |
| `floor_weighted` | proportional to the provable USD floor of travel + AI claims | transport only |
| `trustrank_random` | uniform over 100 honest seeds drawn at random per seed | transport only |

`verified_context` and `floor_weighted` are personalized PageRank on attested teleport (called
naive PPR below); `floor_weighted` is TrustRank (Gyongyi et al. 2004) with seeds priced by their
floor. `trustrank_random` is TrustRank with unpriced random seeds: spend cannot buy seed status,
so a target either reaches the top 1% through attack edges at $0 or not at all.

**Run.** `python tasks/manipulation_cost/baseline.py` (about 4 minutes). Writes `results.json`.

**Results (synthetic).** Each cell: median minimum spend to reach the top 1%, then after the
semicolon the share of the 500 pairs that reach it at $0. Attested mass = sum of tiers unless
marked floor. Every target reaches the top 1% somewhere on the grid under every ranker except
TrustRank with random seeds.

Attack edges endorse the sybils:

| ranker | g = 0 | g = 1 | g = 5 | g = 20 | g = 100 |
|---|---|---|---|---|---|
| raw PageRank | $0; 100% | $0; 100% | $0; 100% | $0; 100% | $0; 100% |
| naive PPR, attested teleport | $5,000; 12.6% | $5,000; 32.2% | $0; 77.8% | $0; 100% | $0; 100% |
| naive PPR, control | $5,000; 6.0% | $5,000; 15.6% | $0; 66.8% | $0; 100% | $0; 100% |
| naive PPR, floor teleport | $25,000; 17.6% | $25,000; 26.6% | $0; 65.4% | $0; 100% | $0; 100% |
| axiom-faithful, 1-hop | $500,000; 0% | $500,000; 0% | $500,000; 0% | $500,000; 0% | $500,000; 0% |
| axiom-faithful, capped multi-hop | $100,000; 0% | $100,000; 0% | $100,000; 0% | $100,000; 0% | $100,000; 0% |
| axiom-faithful, multi-hop, floor | $250,000; 0% | $250,000; 0% | $250,000; 0% | $75,000; 0% | $25,000; 0% |
| TrustRank, random seeds | not reached; 0.4% | not reached; 0.6% | not reached; 2.8% | not reached; 15.6% | $0; 71.0% |

Attack edges endorse the target directly:

| ranker | g = 0 | g = 1 | g = 5 | g = 20 | g = 100 |
|---|---|---|---|---|---|
| raw PageRank | $0; 100% | $0; 100% | $0; 100% | $0; 100% | $0; 100% |
| naive PPR, attested teleport | $5,000; 12.6% | $5,000; 36.4% | $0; 89.0% | $0; 100% | $0; 100% |
| axiom-faithful, 1-hop | $500,000; 0% | $100,000; 0.4% | $1,000; 39.6% | $0; 100% | $0; 100% |
| axiom-faithful, 1-hop, control | $500,000; 0% | $100,000; 0.4% | $1,500; 34.8% | $0; 100% | $0; 100% |
| axiom-faithful, capped multi-hop | $100,000; 0% | $100,000; 0.6% | $5,000; 24.2% | $0; 100% | $0; 100% |
| axiom-faithful, 1-hop, floor | $750,000; 0% | $750,000; 0.6% | $500,000; 12.8% | $0; 90.0% | $0; 100% |
| axiom-faithful, multi-hop, floor | $250,000; 0% | $250,000; 0.8% | $75,000; 11.6% | $0; 88.4% | $0; 100% |

All other cells (floor variants, controls) are in `results.json`.

**Findings.**

- Under naive PPR, 12.6% (attested teleport) and 17.6% (floor teleport) of targets reach the top
  1% at g = 0 with no spend. Zeroing the target's own claims cuts that to 6.0% and 6.2%. The rest
  is the target's incoming honest endorsements, recirculated by the link farm. Under the
  axiom-faithful rankers no target reaches the top 1% at g = 0 without spend, with or without the
  control.
- Naive PPR loses its price as g grows under both endpoint rules: from g = 5 the median spend is $0.
- Axiom-faithful rankers hold their price when attack edges land on sybils: a coalition with no
  attested mass cannot relay mass back to the target, so the median stays at $500,000 (1-hop) and
  $100,000 (capped multi-hop) at every g. Under the floor variant of the multi-hop ranker it falls
  from $250,000 to $25,000 at g = 100, because funded sybils relay attack-edge mass.
- When attack edges land on the target, from g = 20 the median spend is $0 under every
  axiom-faithful variant (88.4% to 100% reach the top 1% for free). Twenty honest endorsements,
  each passing up to 0.85 of its giver's attested mass, cross the top-1% threshold. The axiom stops
  edges from creating mass and does not price an endorsement, so in this setup bought or coerced
  endorsements remain the cheap route.
- In the (m, k) grid the cheapest naive-PPR attacks use small coalitions (`grid_share_top1`).

**Mechanism (a property of this flat generator).** Personalized PageRank scores in rep-synth are
flat: the top-1% threshold is 3.86 times the mean score under attested teleport, 4.64 under floor
teleport and 3.63 under raw PageRank. 40.6% of accounts give no endorsement and 36.6% give one, so
an attack edge from such an account carries most of its mass into the coalition. The link farm
(target to sybils and back) multiplies what reaches the target by up to 1/(1 - alpha^2) = 3.60 at
alpha = 0.85, which is about the size of that threshold. A few attack edges, or the target's own
mass, cross it under naive PPR. The axiom-faithful rankers remove the multiplier and keep the flat
threshold, so twenty direct endorsements still suffice.

## Axiom-faithful ranker

The paper's operator (Definition 3.1, the uniform incidence operator) is a damped multi-hop walk with
restart, the family of the personalized PageRank above. The ranker below adds an edge rule of this
repository, "edges transport attested mass but cannot create it", in two forwarding variants.

**Naive PPR on attested teleport** (`verified_context`, `floor_weighted`): personalized PageRank
whose teleport is attested mass. Received mass is forwarded again on every hop, so it can
circulate through a coalition and come back to the target.

**Axiom-faithful ranker.** Each account v holds attested mass a(v): the sum of its tiers
(`axiom*_verified` in `results.json`) or the provable USD floor of its travel and AI claims
(`axiom*_floor`). Mass moves in hops with share beta = 0.85 (the PageRank damping):

1. Hop 0: an account with at least one out-edge forwards beta * a(v), split evenly over its
   out-edges, and keeps the rest. An account with no out-edges keeps all of a(v). An honest account
   that endorses the coalition therefore gives away part of its own weight.
2. At each later hop, an account forwards at most beta * min(inflow, a(v)): it can relay received
   mass only up to its own attested mass. An account with no attested mass relays nothing.
3. Whatever is not forwarded is kept. Score = total mass kept over all hops.
4. `axiom1` (1-hop): only hop 0 forwards; received mass is never forwarded. `axiom3` (capped
   multi-hop): hops 0, 1 and 2 forward under rule 2, and inflow after the last hop is kept.

Properties, by construction: total score equals total attested mass (nothing is created); an
account scores at most its own mass plus what its endorsers forward to it; a coalition with no
attested mass cannot relay mass back to the target; spending on sybil claims buys relay capacity
as well as their own mass.

**Attack-edge endpoint.** The sweep runs both endpoint rules: `sybil` (each of the g honest
attack edges endorses a sybil, as above) and `target` (each endorses the target directly).

## Part 2: acquire-versus-burn boundary (`burn.py`)

The paper treats this in Section 7: the break-even condition in closed form (Section 7.1), its
check against simulation with the whole-round form (Section 7.2) and expected attack profit across
eight mechanisms (Section 7.3). The synthetic run below is a harness check of the closed form on
rep-synth and is not in the paper.

**Simulation.** An attacker acquires one identity at cost C and burns it: it transacts with the
identity's gates and extracts x per accepted interaction until the gates stop accepting.

| symbol | meaning | grid |
|---|---|---|
| C | acquisition cost of the identity | $1,000 (the tier-2 floor) |
| x | value extracted per accepted interaction | $1, 2, 5, 10, 20, 50, 100, 200, 500 |
| p | probability that one interaction is detected | 0.01, 0.02, 0.05, 0.1, 0.2, 0.5 |
| lambda | interactions per unit time | 1 |
| tau | time for a revocation to cross one edge | 0, 1, 5, 20, 100 |

The burner identity is a random account of rep-synth with at least one neighbour in the
undirected invite + endorse graph. Its gates are its neighbours (1-hop) or every account within
two hops (2-hop). Each interaction goes to a uniformly drawn gate. Interactions up to and
including the first detected one are accepted (geometric, mean 1/p). The revocation then starts
at the burner and travels along edges: a gate d hops away refuses after d times tau. Refused
interactions extract nothing. 2,000 burners over 10 seeds per (p, tau). The plotted quantity is
realised extraction over acquisition cost, x times accepted interactions divided by C.

**Closed form.** Burn pays iff x(1/p + lambda tau) > C. It assumes every gate is revoked tau
after detection. This is the continuous-arrival approximation of the paper (Section 7.1,
condition (2)), with the interaction rate written lambda here and beta in the paper, and without
the cap n_max on counterparties.

**Run.** `python tasks/manipulation_cost/burn.py` (a few seconds). Writes `burn_results.json`
and `burn_boundary.png` (title: acquire-versus-burn boundary).

**Results (synthetic).**

- 1-hop gates: simulation and closed form agree within 4.1% on expected accepted interactions in
  every (p, tau) cell. 4 of 270 (p, tau, x) cells flip sign, all with both values within 5% of C
  (Monte Carlo noise at the boundary).
- 2-hop gates: agreement within 4.0% at tau = 0. For tau > 0 the simulation exceeds the closed
  form by up to 76.4% (p = 0.5, tau = 100: 179.9 accepted interactions against 102). The gates sit
  1.772 hops from the burner on average, so revocation reaches part of them only after 2 tau.
  The simulated means are close to 1/p + 1.772 lambda tau (p = 0.5, tau = 100: 179.2).
- Disagreements with the closed form, labelled in the figure: 5 of 270 2-hop cells where the
  burn pays in simulation and not in the closed form, beyond noise:

| p | tau | x | realised / C | closed form / C |
|---|---|---|---|---|
| 0.01 | 100 | $5 | 1.38 | 1.00 |
| 0.02 | 100 | $5 | 1.14 | 0.75 |
| 0.05 | 20 | $20 | 1.11 | 0.80 |
| 0.2 | 5 | $100 | 1.38 | 1.00 |
| 0.5 | 5 | $100 | 1.08 | 0.70 |

  4 more 2-hop cells flip sign with both values within 5% of C, labelled "tie".
- Boundary values: at p = 0.1 the break-even x is $97.7 in simulation against $100 in the closed
  form at tau = 0, and $5.36 against $9.09 at tau = 100.

The closed form undercounts when revocation has to travel more than one edge. The simulation
does not model the burner choosing gates that have not yet revoked, so its numbers are not an
upper bound either.
