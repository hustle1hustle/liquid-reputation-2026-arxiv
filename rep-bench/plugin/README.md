# plugin

The plug-in interface of the benchmark: a mechanism is one registered class, it sees a restricted
read-only view, and one black-box attacker prices every mechanism the same way.

| file | what |
|---|---|
| `api.py` | `Mechanism` (the interface), `View` (what a mechanism may see), `Purchasables` and `Stake` (the declared menu), `register` (the registry) |
| `harness.py` | `PluginSim`: the simulator of the paper's loops, with the score taken from a mechanism through a `View`; honest newcomers of the attack world (`add_arrivals`); `Market` (prices outside the mechanism) |
| `attacker.py` | `BlackBoxAttacker`: least-cost purchase for a given goal, found by querying `score` and `admit` only |
| `mechanisms.py` | the mechanisms of the paper as adapters (13 registered names) and one control, `incumbents_only` |
| `bench.py` | the three questions for one mechanism (`b1_run`, `b2_run`, `b3_run`), aggregation, `benchmark(name, ...)` |
| `scorecard_public.py` | the scorecard for every registered name; CSV, JSON and LaTeX |
| `validate_blackbox.py` | black-box attacker against the hand-written attackers on the same seeds and rings |
| `probe.py` | the probe of the information barrier: features computed from a view alone, and classifiers on them |

## Commands

```sh
sh scripts/scorecard_synthetic.sh                    # public scorecard, synthetic graph, 20 seeds
python -I plugin/scorecard_public.py forest --data-dir /path/to/rep_web --out /path/outside/the/package
NPROC=2 VAL_SEEDS=20 python -I plugin/validate_blackbox.py playground
python -I tests/test_plugin.py                       # barrier, probe, registry, determinism, end to end, side channel, stake convention
python -I examples/add_mechanism.py                  # add a toy mechanism and print its benchmark numbers
```

Environment: `NPROC` (processes, default 2), `SC_SEEDS` (default 20), `SC_SEEDS_B3` (default
`SC_SEEDS`), `SC_HORIZON` (rounds of the newcomer design, default 200), `SC_MECHS`
(comma-separated subset), `VAL_SEEDS` (default 10), `VAL_ANALYZE_ONLY=1` (tables from existing
per-seed files). Finished per-seed
files are reused. Outputs go to `plugin/out/` (scorecard) and `plugin/out_validate/` (validation)
unless `--out` is given. For the forest world give `--out` a directory outside the package.

## The interface in ten lines

```python
class Mechanism:
    purchasables = None                 # optional: Purchasables(facts, stake, wash), the attacker's menu
    def reset(self, view, seed): ...    # optional: once, before round 0
    def score(self, view, intent): ...  # required: nonnegative score per identity, length view.n
    def admit(self, view, intent): ...  # optional: boolean mask, False = never listed

@register("my_mechanism", label="my mechanism")
class Mine(Mechanism):
    def score(self, view, intent):
        return np.asarray(view.adjacency().sum(0)).ravel()
```

`view` gives: `n`, `n_intents`, `round`, `arrived`, `present`, `provider`, `principal`, `claims`,
`facts`, `stakes`, `multiplicity`, `delegation`, `graph_id`, `adjacency()`, `edges()`,
`provider_counts()`, `log()`, `pair_counts()`, `modified(...)`. It does not give true quality,
skill, fit, tastes, ring membership or any attacker flag.

## What the barrier guarantees, and what it does not

Guaranteed, and tested (`tests/test_plugin.py`):

1. *No reference.* The mechanism object is never handed the simulator. Every array in a `View` is
   a copy with the write flag off, the `View` rejects attribute assignment, and it holds no
   reference to the simulator. The test walks every object reachable from a view and from a
   mechanism that has been run, and fails if the simulator, or an array that shares memory with
   ground truth or equals true quality or the ring flag, is reachable.
2. *No tell in how an identity is stored.* A probe that receives only the view
   (`plugin/probe.py`) cannot pick out a ring identity from its index, its delegation rows (count,
   share, generation, multiplicity, position in the table), its flags, the number of intents it
   declares, its round of arrival, a stake of exactly zero, or a log row older than its own
   arrival. Its accuracy among the identities that arrived in the round of entry is the chance
   level, 0.5. This holds because:
   - identities present at reset keep the order of the world; every later slot (a ring's
     identities, honest newcomers, their sub-agent nodes, slots never used) gets its view index
     from a random permutation drawn per seed, so an index says "present at reset or not" and
     nothing more;
   - every identity that registers after reset, honest or not, carries its spawned sub-agents as
     one merged node with the same fanout, depth and delegation rows; the sub-agents of the
     identities present at reset are separate nodes;
   - in the attack world of the scorecard as many honest newcomers arrive as ring identities, in
     the same round and the same intents, each declaring one intent as a ring identity does;
   - where no stake is required every identity holds a negligible random stake;
   - the log has one row per (round, requester, provider, intent), sorted, and wash interactions
     are merged into the rows of the round that has just closed;
   - a registration and a wash interaction both happen between two rounds and both carry the stamp
     of the round that has just closed, so the rule "a log row older than the identity's own
     arrival" fires on no late arrival (before this was aligned it fired on ring identities only).
3. *Nothing a mechanism records while the attacker queries it reaches the live mechanism.* The
   attacker's queries run in a forked child process, and every search is confirmed by a fresh
   copy of the live mechanism (`attacker.py`, "Isolation"). The test `test_side_channel` runs a
   mechanism that keeps class-level state and compares the views of one round: with the queries
   in the same process it marks the ring's identities; with the default it marks nobody. This
   needs `os.fork`; without it the queries run on a deep copy in the same process and class-level
   state leaks.
4. *Two call paths (tab:limits, row 2; open).* The live round asks the mechanism through
   `score_all` and `admit_all`; the attacker asks `score(view, k)` and `admit(view, k)` for its
   own intent. A mechanism can tell the two apart by the method called. Routing both through
   `api.evaluate` closes this but changes the attacker's solver precision (the standing rankers
   solve per intent to a tighter tolerance) and so the published B2 numbers; it is left for a
   later version. `test_call_path_open` pins the limit.

Not guaranteed:

1. *What a deployed mechanism could observe is in the view, and it separates a ring.* The probe on
   those features tells ring identities from honest newcomers with a cross-validated accuracy of
   1.000 among late principals and 0.853 among their sub-agent nodes (synthetic graph, 5 seeds,
   three mechanisms, four ring sets, three rounds after entry; chance 0.5). Single rules that do
   it, each "ring if ...", with the share of ring identities among those it fires on (precision)
   and its accuracy:
   - *no reciprocated edge with an identity present at reset*: precision 1.000, accuracy 1.000
     among late principals. An honest newcomer is invited by an incumbent, both ways; a ring's
     attack edges point at it and are not returned. A property of the attack.
   - *edges to other late arrivals* (AUC 1.00): a ring vouches for itself. A property of the
     attack.
   - *a sub-agent node links to a node that is not its delegation owner*: precision 1.000,
     accuracy 0.853 among late sub-agent nodes. In a hub ring the sub-agent node of every
     supporter links to the hub (3,630 of the 4,005 sub-agent nodes of hub rings; none of the
     1,140 of cliques, whose nodes link to their own member; none of the 5,145 honest ones). A
     property of the hub topology of the paper, which the attacker does not rewire. A mechanism
     that refuses every identity that receives such an edge refuses the hub and no honest
     newcomer. In a check on two seeds (standing with that rule, 16 ring variants) the ring was
     never selected in 4 variants against 1 under plain standing (the hub rings of ten and of
     thirty at rank 3 and the hub ring of thirty at rank 20 in addition); in the other hub
     variants a supporter is listed in the hub's place, and the cliques are not touched. An
     earlier version of this file said that nothing separates the sub-agent nodes; that was
     wrong.
   - *a stake below 1e-5*: precision 1.000, accuracy 0.974 among late principals, and *a stake
     that differs from the facts by more than 1e-5*: precision 1.000, accuracy 0.621. A convention
     of the harness, not of the attack: where no stake is required an honest provider holds its
     facts as stake. The attacker can mimic the convention and pays for it (`attacker.py`, "The
     honest stake convention"); it does so only against a mechanism that responds to it, so the
     difference stays visible in the views of the mechanisms that do not. The test
     `test_stake_convention` checks that a rule on it does not keep a ring out for free.
   - *a log row in the identity's own round of arrival*: precision 1.000, fires on 806 of 5,145
     ring principals (those that wash on entry) and on no honest newcomer. A ring that washes on
     entry does so before its first round; an honest newcomer has no interaction before its first
     round. Against a mechanism that refuses on such rows the attacker finds no wash plan at
     entry, tries again before each of the next three rounds and enters late
     (`attacker.LATE_ROUNDS`; the test `test_late_entry`). A rule with a longer window than three
     rounds still keeps a washing ring out, and refuses the honest newcomers that interact within
     the window, which the scorecard charges.
   - *the attacker cannot buy an invitation.* The rule "no reciprocated edge with an identity
     present at reset" above is exact because the attack edges of the benchmark point one way. A
     mechanism that lists a late arrival only if an incumbent has an edge to it and from it keeps
     every ring of this benchmark out and lists every honest newcomer. Whether that is free in the
     world depends on the price of an incumbent's invitation, which the benchmark does not model.
   - weaker: attested facts (AUC 0.15: ring supporters often buy nothing and the rest buy the
     market's bundles), edges received from late arrivals and reciprocated edges (0.65, 0.64),
     interactions received and requested (0.57, 0.56), success rate (0.52).
   A mechanism may use all of these. They are what the benchmark is about, and the attacker pays
   for the ones it can buy.
2. *The round of arrival is in the view.* A mechanism can refuse everyone who arrives late. The
   control `incumbents_only` does exactly that; the scorecard charges it with the honest newcomers
   it does not list.
3. *A merged sub-agent node marks a late arrival.* It marks ring identities and honest newcomers
   alike, so it carries the same information as the round of arrival.
4. *Outside the attack world of the scorecard the arrivals are not matched.* In the validation
   against the hand-written attackers (`validate_blackbox.py`) no honest newcomer arrives, as in
   the hand-written simulations, so there "arrived at round 10" identifies the ring. In B3 the
   only arrivals are the ten honest newcomers.
5. *It is not a sandbox.* The barrier works inside one Python process. It stops a mechanism
   written against the interface from reading ground truth by mistake or by an ordinary attribute
   path. It does not stop code that sets out to break the interpreter (frame inspection,
   `gc.get_objects()`); a hosted leaderboard would have to run submissions in a separate process
   and pass views over a pipe.
6. *A mechanism that looks outside the view can tell a query from a live call.* A hypothetical
   view has the format of a live one, and state kept in the instance, its class or its modules
   does not carry over from the attacker's queries (guaranteed item 3). A mechanism that reads
   its process id, the clock, a file, a socket or shared memory can still tell that it is being
   queried, or carry what it saw into the live run. That is outside what was tested.
7. *The seed and the graph id are tells (tab:limits, rows 1 and 2b; open).* `reset` receives the
   seed, which keys the permutation of the view indices, and late slots are filled in order (a
   ring's before the honest newcomers'); the seed can also be read from the incumbents' stake ties.
   A mechanism that replays the public harness can undo the permutation and refuse the earlier
   late slots. And the `graph_id` of a hypothetical view with wash is derived differently from a
   live one's, so a mechanism can tell a wash query from a live call. Closing either needs a
   secret drawn per run from outside the package.

## What the black-box attacker does

Read the docstring of `attacker.py`. In short: the ring (hub or clique, M identities, g attack
edges) and the goal (a target rank) are given; the attacker searches fact bundles, a stake and wash
interactions for its members so that its best member is strictly above the honest provider at the
target rank, at the least cost it can find, and falls back to rank 5, 10, 20 when the target
cannot be reached. It uses at most 200 mechanism evaluations per search and reports how many it
used: one search per ring and goal at entry, a second one with its own budget where holding the
stake an honest provider holds changes what the mechanism returns, and one per ring and round
where wash is topped up. The cost it reports is an upper bound on the least cost: the search covers a restricted
family of plans and assumes that buying more never hurts (it checks this on the plans it evaluated
and reports violations).

The attacker does not choose its goal. The scorecard runs the hub ring of ten at the goals rank 3,
5, 10 and 20 and reports, per mechanism, the lowest break-even ratio over the four (the highest
expected profit at the evaluation point p = 0.1, tau = 2), next to the fixed goals. The goals are
paired: four sets of eight rings are run per seed, the hub ring of ten sits on the same five
intents in every set and its goal rotates, so within a seed each goal attacks each of those five
intents once. The interval of the lowest ratio resamples seeds and takes the lowest goal again
inside every resample; a goal is named as the best only if it is the lowest in at least 95% of the
resamples, otherwise the output says that no goal is clearly best. The result file also gives r*
per goal and split by the size of the intent (large: more honest providers claim the intent when
the rings enter than the median over all pairs of seed and intent of the world). The expectation
is the mean over seeds of the simulated runs; it is computed by the scorecard, not by the attacker
before it buys. For a clique of ten the scorecard also runs the plan in which every member must
reach the goal, because the least-cost plan for the best member alone can put one member at the
edge of the shortlist and win almost nothing; the four clique variants share one intent per seed.

Two codes appear in place of a ratio. "never": in no seed is the ring selected through the
ranking. "0": it is selected in at least one seed and its purchase costs nothing. One seed in
which a ring wins a selection for free turns "never" into "0", so the code can change with the
number of seeds; the result file gives the number of seeds with a selection.

"Not listed" (honest newcomers) means not eligible: not admitted, or a score of zero. It does not
measure whether newcomers are served. Under standing with conserved transport on the synthetic
graph every honest newcomer is listed, 99.8% of them never reach the shortlist within the 40
rounds, and a newcomer gets 0.0054 selections per round against 0.044 for an incumbent provider of
the same intents; 0.0030 of those come through the ranking (they go to the few that reach the
shortlist) and the rest from the exploration slots of the harness.

Still hand-written, not behind the interface: the ring topologies (hub, clique), re-entry after
revocation and identities bound to persons (`reentry/`), the build-then-milk attacker (`milk/`),
and the exploration policies of the newcomer designs (`core/q3_strict.py`, `lockin/`,
`freshwindow/`, `manyarm/`). Which numbers of the paper come from which attacker: the tables with
labels `tab:scorecardpublic`, `tab:scorecardpublicb2`, `tab:scorecardforestbb` and
`tab:scorecardforestbbb2` come from the black-box attacker; every other attack number comes from
the hand-written attackers in `attack_profit/`, `reentry/` and `milk/`.
