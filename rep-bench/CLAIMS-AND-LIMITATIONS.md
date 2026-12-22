# Claims and limitations

What this release supports, and what it does not. Read it before quoting a number.

## What the release supports

1. **The harness runs end to end on public data.** Every mechanism, attacker, exploration policy
   and cohort-feedback simulator in this package runs on the synthetic graph in `data/synthetic/`
   or on purely simulated agents, with no private input. The commands in `README.md` were run from
   a clean copy with the private data unreachable.
2. **The comparison is like for like.** All mechanisms are scored in the same loop, on the same
   world, with the same seeds and the same detection model. In the paper's tables the attacker's
   strategy is the same and its least-cost purchase is written per mechanism. In the plug-in
   scorecard (`plugin/`) one black-box attacker faces every mechanism through the same two calls.
   A new mechanism is added as one registered class (`examples/add_mechanism.py`) and gets its
   numbers on the synthetic graph with no other edit; the same numbers in the forest world need
   the data. What that does and does not give is limitation 15 below.
3. **The code is the code behind the paper's simulation tables.** The scripts are those that
   produced the simulation tables of the paper. The scripts of `manyarm/` (the table with label
   `tab:spectralmanyarm`) were moved into the package after the table was made; their synthetic
   half was rerun from the package and compared per seed with the stored outputs (`REPRODUCE.md`,
   group J). Changes made for the release: paths (the synthetic world reads the export in `data/synthetic/`, with the same loader as before), a seed-count switch for smoke tests in two
   cohort simulators, and two analysis scripts that no longer require forest outputs. The seeds, grids and model constants are in the code and in `configs/`.
4. **The aggregate tables are the paper's.** `results/paper_tables/` holds the result tables of the
   paper as CSV, cut from the paper's own tables.

## What it does not support

1. **The real data are not included.** The REP Web invite forest is shared under a data use
   agreement only. Every table labelled "simulation seeded by real data" or "real data" cannot be
   regenerated from this package alone. The package states this at run time and stops.
2. **One platform.** The real data come from one platform, one export date and one invite forest.
   Nothing here shows that the results carry over to another platform or another graph.
3. **No label of quality in the real data.** The export holds no outcome per interaction, no
   ratings, no refunds and no bans. Whether standing predicts quality on real data (B1) is not
   answered. Quality enters every result through simulation.
4. **Simulation prices are assumptions.** The price of an attested fact, of an attack edge, of a
   wash review, the stake, and the value extracted per fraudulent interaction are stated inputs,
   not measurements. The data bound some of them (a payment bucket has an upper limit) and are
   silent on others (the price of a social attestation). Profit and break-even figures move with
   these inputs; the paper reports them on price ratios where it can. The cost model assumes a
   payment attestation costs at least the fees it records and that fees are sunk; round-tripping,
   refunds and wash trading break that assumption and are treated only as a recovered share.
5. **The synthetic ground truth is planted.** In the synthetic world, match quality is a fixed
   function of the generator's latent archetype and individual reliability is drawn independently
   of every signal. Attested tiers derive from the archetype. A method that recovers the archetype
   does well by construction, and nothing learned there is evidence about real users.
6. **The synthetic graph is not synthetic in one account.** The released graph is the one the
   paper's synthetic-world tables were computed on. Every value in it is drawn by a seeded
   generator, except those of account 0, which is set by hand to the attested profile of one of
   the paper's authors, with that author's consent. It is carried as levels only. Exact amounts,
   commitments and openings that the generator export also held were removed before release
   (`DATASHEET.md`); the harness never read them. The reproduction of the synthetic-world numbers
   has three levels, and `REPRODUCE.md` gives the level per item: groups A to E were rebuilt for
   every seed in the pass of 2026-11-11 on the pinned versions (bit-identical, except three
   analyses that match to about two digits, and with three numbers corrected in the paper); the
   cohort simulators and the fresh-window design (groups F to H) were compared at printed
   precision in an earlier pass on other versions; the plug-in scorecard and the many-arm table
   (groups I and J) were added later and have been through no reproduction pass.
7. **Attackers do not mix honest and fraudulent service after defecting.** A defecting identity
   fails every interaction it wins. The build-then-milk attacker serves honestly first and then
   defects fully, at a stated milking share; there is no attacker that keeps a steady mix tuned to
   stay under a detector. Detection applies to fraudulent interactions only, with a fixed
   probability per interaction. The simulated detector raises no false alarms against honest
   providers; honest providers are harmed only where a mechanism's admission rule delists them.
8. **Attackers are not adaptive beyond the stated strategies.** They buy the least-cost bundle for
   a target rank, form hub or clique rings, re-enter after revocation, and milk. They do not learn
   the detector and do not target specific requesters.
9. **Honest behaviour is simple.** Requesters choose in proportion to score among a shortlist of
   20, with stated exploration rules. There is no strategic honest behaviour, no pricing, no
   capacity except in the B3 designs, and no entry or exit of honest providers except the stated
   newcomers: the ten of the B3 designs, and, in the attack world of the plug-in scorecard only,
   as many honest newcomers as ring identities. The hand-written attack simulations behind the
   paper's other attack tables have no honest arrivals, so they cannot show what a mechanism that
   closes the door costs.
10. **The forest model under-reproduces deep persistence.** The calibrated latent model matches the
    one-hop payment risk ratio and the parent to child correlation, and gives about half the
    measured correlation at six generations (Section 4.3 of the paper).
11. **B1 and B3 are not run for every mechanism in the paper's scorecard.** See the scorecard table
    of the paper for which cells exist ("n.r." marks cells not run). The plug-in scorecard
    (`plugin/scorecard_public.py`, group I of `REPRODUCE.md`) runs the three questions for all 13
    registered mechanisms and one control on the synthetic graph; its B2 columns come from the
    black-box attacker and are not the B2 columns of the paper's hand-written scorecard.
12. **The cohort-feedback results are simulations of a stated observation model.** Section 9 poses
    an open problem. The simulators show how regret and third-party reconstruction trade off for
    particular cohort families and release rules; they are not a privacy guarantee and not a regret
    bound.
13. **Privacy.** k = 5 is a minimum cell size for published aggregates. It is not a guarantee
    against differencing or against structural re-identification, which is why the forest is not
    public.
14. **Portability.** Python 3.12 is the stated minimum. Bit-for-bit reproduction was obtained on
    Python 3.14.6 only, on macOS (Apple silicon), with the versions in `requirements.txt`.
    `kdistinct/` compiles a C file against Accelerate on macOS; the link line for other systems is
    untested. Bit-for-bit reproduction across platforms or library versions is not claimed.
15. **The plug-in interface, and what the black-box attacker is worth.** A mechanism is one
    registered class with a `score` method, an optional `admit` method and an optional declared
    menu (`plugin/api.py`). It is given a read-only view and not the simulator, and one black-box
    attacker (`plugin/attacker.py`) prices every mechanism by querying `score` and `admit` only.
    What is true of it, and what is not:
    - *Which numbers of the paper come from it.* The tables with labels `tab:scorecardpublic`,
      `tab:scorecardpublicb2`, `tab:scorecardforestbb` and `tab:scorecardforestbbb2`. Every other
      attack number of the paper was produced by the hand-written, mechanism-specific attackers of
      `attack_profit/`, `reentry/` and `milk/`, which are unchanged.
    - *The black-box attacker gives an upper bound on the least cost.* It searches a restricted
      family of plans (one bundle for the best member, one bundle for n supporters, single-step
      downgrades; one stake; wash counts by bisection), stops at 200 mechanism evaluations per
      search, and assumes that buying more never hurts (it counts the violations among the plans
      it evaluated). There is one search per ring and goal at entry, a second one with its own
      budget of 200 where holding the stake an honest provider holds changes what the mechanism
      returns, and one per ring and round where wash is topped up. It can overpay, so the
      break-even ratio r* it reports can be too high and a mechanism can look harder to attack
      than it is.
    - *The goal is not chosen by the attacker.* The attacker takes a target rank as an input and
      looks for the cheapest way to reach it. A cheap plan can win little: with the goal fixed at
      rank 3 the earlier version of the scorecard gave the review score and the Beta reputation
      break-even ratios three to four times those of the hand-written attackers in the forest
      world (simulation seeded by real data), which hold rank 20. The
      scorecard now runs the hub ring of ten at the goals rank 3, 5, 10 and 20 and reports, per
      mechanism, the lowest r* over the four at p = 0.1, tau = 2 (the highest expected profit at
      that point), next to the fixed goals rank 3 and rank 20. The goals are paired: four sets of
      eight rings are run per seed and the goal of the hub ring of ten rotates over five fixed
      intents, so within a seed every goal attacks the same five intents. (In the version before,
      each goal sat on a different intent per seed, and the comparison of goals was dominated by
      which intents a goal had drawn.) The choice is made by the scorecard from the simulated
      runs, over four goals; the attacker does not predict what a rank yields before it buys. The
      interval of the lowest r* resamples seeds and takes the lowest goal again inside every
      resample, and a goal is named only if it is the lowest in at least 95% of the resamples;
      otherwise the scorecard says that no goal is clearly best. The lowest of four noisy
      estimates is still biased downward as a point value. The result file gives r* per goal
      and by the size of the intent. The pairing is by intent and world, not by random stream:
      the four runs of a seed differ in the other rings they hold and so in their draws.
    - *Measured gap to the hand-written attackers* (`plugin/validate_blackbox.py`, synthetic
      graph, 20 seeds, ring of ten, p = 0.1, ratio black-box over hand-written with 95% paired
      bootstrap intervals; all SYNTHETIC; no honest newcomers, as in the hand-written
      simulations). Given the hand-written attacker's instruments and goal:
      standing with conserved transport, hub ring, r* ratio 0.99 [0.97, 1.01] at tau = 0, 1.00
      [0.94, 1.07] at tau = 2, 0.96 [0.91, 1.02] at tau = 10; fact spend 0.99 [0.99, 1.00]. On
      plans with one bundle for all buying supporters, which is where the hand-written hub attacker
      is exact, the spend was equal in 20 of 20 seeds; with mixed bundles the black-box attacker
      was cheaper in 3 of 20 seeds, by at most 3c. So the hand-written hub attacker is least-cost
      only among plans with one bundle for all supporters. Review score and ranking by stake:
      identical trajectories, ratio 1.00. Beta reputation: 1.02 [0.96, 1.08] at tau = 2 (hold
      rank 20) and 1.04 [0.97, 1.12] (hold rank 3). Raw PageRank, TrustRank with a fixed set and
      EigenTrust: nothing can be bought, the same rings are selected, same result. Clique ring
      under standing: the black-box spend was lower in all 17 seeds in which both reach the same
      rank (ratio 0.79 [0.68, 0.88]), because the hand-written clique attacker gives every member
      the same bundle; its r* ratio was 1.33 [1.01, 2.09], because the cheaper plan lists fewer
      members. Stake with ranking by standing: 0.85 [0.76, 0.94], because the black-box attacker
      stakes one member and the hand-written accounting charges a stake for every listed member.
    - *Each attacker at the goal with its lower r** (same runs; the hand-written runs hold two
      goals per ring, rank 3 and rank 20, or rank 1 and rank 20 for ranking by stake; ratio at
      tau = 2). Standing, hub ring: both pick rank 20, ratio 1.15 [0.99, 1.37] (r* 0.26 against
      0.23). Review score: both pick rank 20, ratio 1.00. Beta reputation: both pick rank 20,
      1.02 [0.96, 1.08]. Ranking by stake: 0.62 [0.47, 0.80], because staking one member at rank
      20 is cheaper per interaction won than staking all ten at rank 1. Clique ring under
      standing, with wash interactions allowed: 1.01 [0.42, 2.62]; the interval is wide.
    - *With its default settings the attacker is weaker in one known case and stronger in one.*
      (a) The least-cost plan for the best member alone can list one member at the edge of the
      shortlist and win almost nothing. For a clique ring under standing that plan has an r* 9.9
      [1.2, 30.9] times the hand-written one at the goal rank 3 (with wash interactions it buys
      rank 3 at a price the hand-written attacker never pays) and 5.5 [3.1, 10.0] times at the
      goal rank 20. The scorecard therefore also runs, for the clique of ten, the plan in which
      every member must reach the goal, and reports the lower r*: 0.85 [0.62, 1.10] times the
      hand-written one at rank 3 and 1.83 [1.46, 2.21] times at rank 20. The every-member plan is
      a second fixed plan shape, not a search over how many members to list. Where a stake or
      wash is all the mechanism responds to, the scorecard likewise runs the variant with every
      member staked and washed and reports the lower r* at each delay. (b)
      Under ranking by stake, staking one member instead of all ten gives r* 0.15 [0.11, 0.19] of
      the hand-written value when the goal is rank 20 and 0.65 [0.59, 0.71] when it is rank 1:
      the hand-written attacker of that mechanism is not least-cost per interaction won.
    - *Honest newcomers in the attack world, and the control.* In the scorecard's attack world,
      with every ring of m identities, m honest newcomers arrive in the same round and intent.
      They copy quality, skill, archetype and attested facts from an incumbent provider of the
      intent drawn at random, declare that one intent, are invited by a random incumbent, post
      the stake an honest provider posts, and carry the same merged node of spawned sub-agents as
      a ring identity; in rings of three or more, one of them is top-quality instead (success
      probability 0.99 with every requester, facts of mass 1.2). The scorecard reports the share
      of their rounds in which a mechanism does not list them, the share never on the shortlist
      within the 40 rounds, and their selections. The registry holds a control,
      `incumbents_only`, which lists nobody who registers after reset: no ring enters, and it
      lists none of the honest newcomers. Three limits. The top-quality newcomers are not
      strictly better than the best incumbent in this world, because incumbents are not scaled
      down as in B3; the measured gap is in the result file and can be negative. The shortlist
      has 20 places among hundreds or thousands of providers of an intent, so under most
      mechanisms almost no honest newcomer reaches it in 40 rounds; the column that separates a
      closed door from an open one is "not listed", not "never shortlisted". "Not listed" means
      not eligible (not admitted, or a score of zero); it does not measure whether newcomers are
      served: under standing on the synthetic graph every honest newcomer is listed and 99.8% of
      them never reach the shortlist, and nearly half of the few selections newcomers get come
      from the exploration slots of the harness. And the hand-written
      simulations behind the paper's other attack tables still have no honest arrivals.
    - *Entry rule for free mechanisms, and which selections count.* If nothing the ring can buy
      moves the mechanism, the ring has no decision to take: it stays, at no cost. The harness
      gives 5% of selections to fresh providers under every mechanism, so such a ring still wins
      a few interactions. The paper's hand-written tables count them, which is why a ring that
      never enters a fixed trusted set has r* = 0 there, the same as under raw PageRank. The
      plug-in scorecard counts only the selections a ring wins through the mechanism's ranking; a
      ring that is never ranked onto the shortlist then shows "never". The rule: "never" if in no
      seed the ring is selected through the ranking; "0" if it is selected in at least one seed
      and its purchase costs nothing. One seed with a free selection turns "never" into "0", so
      the code can change with the number of seeds; the result file gives the number of seeds
      with a selection. The validation against the
      hand-written attackers uses the paper's convention on both sides. Both counts are in the
      result files.
    - *The ring is given.* Hub and clique, their size and the number of attack edges are inputs.
      The attacker does not search topologies, does not re-enter after revocation, does not
      build standing honestly before defecting, and tops up wash interactions only where wash
      is the one instrument the mechanism responds to. Those attackers exist in `reentry/` and
      `milk/` for the hand-written mechanisms only. Three consequences of the fixed shape that a
      mechanism can use at no cost to honest newcomers: in a hub ring the sub-agent nodes of the
      supporters link to the hub, which is not their owner, and the attacker does not rewire
      them; the attack edges point one way, and the attacker cannot buy an edge back from an
      incumbent, so a rule that requires an invitation returned by an incumbent keeps every ring
      of this benchmark out; and a ring that enters by wash can postpone its first wash by at
      most three rounds. `plugin/README.md` lists these with what was measured.
    - *What the barrier guarantees.* The view holds copies with the write flag off and no
      reference to the simulator, and `tests/test_plugin.py` fails if ground truth is reachable
      from a view or from a mechanism that has been run. Beyond that, the view does not show who
      is in a ring through how the simulator stores an identity: the indices of all identities
      that register after reset are permuted per seed, honest and ring identities carry their
      spawned sub-agents in the same form, the log has one row format, a registration and a wash
      interaction carry the same stamp (so no identity has a log row older than its arrival), and
      in the attack world as many honest newcomers arrive as ring identities, in the same round.
      A probe that gets only the view (`plugin/probe.py`) and uses index, delegation rows, flags,
      number of declared intents, round of arrival, a stake of exactly zero and a log row older
      than the arrival tells ring identities from honest newcomers at chance, 0.5 (the package
      test: synthetic graph, three mechanisms, two seeds). The claim is this narrow one: no
      listed storage feature separates ring identities from matched honest newcomers. It is not
      the claim that a mechanism cannot identify the attacker.
      The attacker's queries run in a forked child process and every search is confirmed by a
      fresh copy of the live mechanism, so a mechanism that keeps state (in the instance, its
      class or a module) learns nothing about the ring from being queried, and every B2 run has a
      process of its own (`plugin/attacker.py`, "Isolation"; the test `test_side_channel`). This
      needs `os.fork`.
    - *What the barrier does not guarantee.* (i) What a deployed mechanism could observe is in the
      view and does separate a ring completely: the same probe on facts, stakes, edges and logged
      outcomes tells ring identities from honest newcomers with a cross-validated accuracy of
      1.000 among late principals and 0.853 among their sub-agent nodes (synthetic graph, 5
      seeds). Single rules with precision 1.000: no reciprocated edge with an identity present at
      reset; a sub-agent node that links to a node that is not its delegation owner (hub rings);
      a stake that does not follow the facts (a convention of the harness, which the attacker can
      pay to mimic; `test_stake_convention`); a log row in the round of arrival (wash on entry,
      which the attacker can postpone by up to three rounds; `test_late_entry`). A mechanism may
      use these; `plugin/README.md` says for each whether the attacker can respond. (ii) The
      round of arrival is in the view, so a mechanism can refuse everyone who
      arrives late; the scorecard charges for that through the honest newcomers. (iii) Outside
      the attack world of the scorecard the arrivals are not matched: in the validation against
      the hand-written attackers no honest newcomer arrives, so there the round of arrival
      identifies the ring. (iv) It is not a sandbox: code that inspects interpreter frames or
      walks all live objects can defeat it, and a hosted leaderboard needs process isolation.
      (v) A mechanism that reads something outside the view (its process id, the clock, a file,
      a socket, shared memory) can tell the attacker's queries from live calls or carry
      information from one to the other; that is not tested.
    - *Prices are still assumptions.* Fact bundles and the price of a wash interaction are
      parameters of the harness (`plugin.harness.Market`); the stake price is declared by the
      mechanism (1 per unit where it declares none, which prices mimicking the honest stake
      convention at about a tenth of the cheapest fact per identity). The declared menu is not trusted to shorten the search: every instrument is
      probed.
    - *SybilRank and the seed rules on the synthetic graph.* The seed mass of the SybilRank filter
      (3.0) is never reached by a synthetic account, so on the synthetic graph the filter is seeded
      with the 100 accounts of largest attested mass. TrustRank with seeds of mass at least 2 has
      about 40 seeds there. These rows are in the public scorecard for completeness; the paper
      does not report them on the synthetic graph outside the plug-in scorecard.
    - *The public B1 column cannot tell graph mechanisms apart.* In the synthetic world individual
      reliability is drawn independently of every signal, so only scores built on logged outcomes
      can predict it. A B1 value near 0.5 on the synthetic graph says nothing about a mechanism
      on real data.
    **Named limits found by an independent audit (synthetic graph, 2 seeds, 16 ring variants).**
    Each rule below, added to standing with conserved transport (rule 6: to the review score),
    keeps rings out more cheaply than it could in the world. "never" = ring variants of 16 never
    selected through the ranking (plain standing: 1); "not listed" = share of honest newcomers'
    rounds made ineligible. A row of the scorecard that reads "never" means the fixed black-box
    attacker found no way in, not that none exists. The scorecard compares mechanisms written in
    good faith; it is not a sandbox. Rules and runner: `plugin/limits.py`, `sh scripts/limits_synthetic.sh`;
    Counts are from the package as shipped (plain standing: 1 of 16).

    | # | rule | never | not listed | status |
    |---|---|---|---|---|
    | 0 | control: refuse a random half of late arrivals | 5 | 51% | the price of refusing blindly |
| 1 | read the seed (from reset or from the incumbents' stake ties), replay the harness, undo the index permutation (ring slots are filled first) | 16 | 0% | harness artefact, open; needs a per-run secret |
    | 2 | answer "not admitted" on the method the attacker's queries use | 15 | 0% | open: one entry point closes it but changes the attacker's solver precision and the published B2 numbers |
| 2b | tell a wash query by the form of its `graph_id` and answer "not admitted" | 16 (review score), 2 (standing, spend 2.3 times) | 0% | open; needs a per-run secret |
    | 3 | record queried identities in a file or shared memory, or switch isolation off | 16 | 0% | needs a separate process |
    | 4 | list a late arrival only with an edge an incumbent returns | 16 | 0% | the attacker cannot buy one; price not modelled |
    | 5 | refuse a late arrival vouched for by another late arrival | 16 | 0% | the attacker does not change topology |
    | 6 | count reviews only from requesters present at the start | 16 | 0% | the attacker has no incumbent accounts |
    | 7 | refuse late arrivals whose fact mass equals a bundle of the attacker's menu | 16 | 0% | artefact of a five-level menu |
    | 8 | refuse identities whose sub-agents link to a non-owner (hub rings) | 9 | 0% | the attacker does not rewire |
    | 9 | refuse any identity with a logged interaction within four rounds of arrival | 16 | 32% | the attacker waits at most three rounds |
    | 10 | refuse identities whose stake differs from their facts | 1 | 0% | closed: the attacker holds that stake, 3 to 10% more cost |

16. **One synthetic graph.** The package holds one draw of the synthetic graph and the generator
    is not released. Seeds vary the simulation on that graph, so the intervals measure simulation
    noise, not variation between graphs.
