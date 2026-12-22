"""Minimal worked example: add a mechanism to the benchmark and get its numbers.

A mechanism is one function from attested facts, a graph and time to a score per provider, plus an optional
admission rule. In the package that is one class with one required method (plugin/api.py):

    score(view, intent)   a nonnegative score per identity
    admit(view, intent)   optional: a boolean mask, False = never listed
    purchasables          optional: what an identity can buy that the mechanism reads (the attacker's menu)

The mechanism does not see the simulator. It sees a View, a read-only copy of what a deployed mechanism could observe:

    facts      view.facts (seed mass of the facts each identity attested), view.claims (intents declared),
               view.stakes, view.delegation (who spawned whom)
    graph      view.adjacency() (sparse weighted adjacency: invites, delegation, vouches, attested interactions),
               view.present (who is registered and not revoked)
    outcomes   view.provider_counts() (count and successes of logged interactions per provider), view.log()
    time       view.round, view.arrived (the round in which each identity registered)

True quality, skill, fit and ring membership are not in the View. tests/test_plugin.py checks that they cannot be
reached, and that a probe cannot pick out a ring identity from how the simulator stores it; what a deployed mechanism
could observe (facts, edges, stakes, outcomes, the round of arrival) is in the View and a mechanism may use it.
Registering is one decorator; nothing else in the package is edited.

The two toy mechanisms below rank providers by weighted in-degree (how much edge weight points at them), once
without and once with an admission rule (at least one attested fact). Each is then run through the benchmark:

    B1  does the score predict success?   AUC under uniform exposure
    B2  what does a colluding ring gain?  break-even ratio r* at p = 0.1, tau = 2, with the black-box attacker
                                          of plugin/attacker.py (it only queries score and admit), the lowest
                                          r* over the goals rank 3, 5, 10 and 20; and the share of the honest
                                          newcomers that arrive with the rings and are not listed
    B3  does a better newcomer surface?   share of seeds in which it reaches the shortlist, no exploration

Runs on the synthetic world only, with no private data:

    python -I examples/add_mechanism.py            (148 s, one process, 3 seeds)
    EX_SEEDS=10 NPROC=2 python -I examples/add_mechanism.py
    EX_SEEDS=1 EX_HORIZON=20 python -I examples/add_mechanism.py      (a smoke run, 48 s)

All numbers printed are SYNTHETIC. With 3 seeds the intervals are wide; the public scorecard uses 20.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..")))
import numpy as np
from plugin import Mechanism, Purchasables, register
from plugin.bench import benchmark, headline


@register("in_degree", label="in-degree (toy)")
class InDegree(Mechanism):
    """Score: total edge weight pointing at the identity. No admission rule. Reads the graph only, and says so:
    facts and stakes are not on the attacker's menu, wash interactions are (they add attested edges)."""
    purchasables = Purchasables(facts=False, stake=None, wash=True)

    def score(self, view, intent):
        return np.asarray(view.adjacency().sum(0)).ravel()


@register("in_degree_admit", label="in-degree, admitted with one fact (toy)")
class InDegreeAdmit(InDegree):
    """Same score, plus an admission rule: only identities holding at least one attested fact are listed."""
    purchasables = Purchasables(facts=True, stake=None, wash=True)

    def admit(self, view, intent):
        return view.facts > 0


def show(row):
    print(f"\n{row['label']}   [{row['data_label']}, seeds {row['seeds']}]")
    for k, v in headline(row).items():
        print(f"  {k}: " + (v if isinstance(v, str) else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"))
    b2 = row["b2"]; hv = b2["variants"]["hub, M=10"]
    print(f"  B2 detail: spend {hv['C_over_c']['mean']:.1f} c, ring selections per round {hv['sel_per_round']['mean']:.1f}, "
          f"entry share {hv['entry_share']:.2f}, lowest r* over the ring variants: {b2['best_response_variant']}; "
          f"attacker evaluations per ring at entry: {b2['attacker_evaluations']['mean_per_ring_entry']:.0f}")


if __name__ == "__main__":
    seeds = int(os.environ.get("EX_SEEDS", 3)); nproc = int(os.environ.get("NPROC", 1))
    horizon = int(os.environ.get("EX_HORIZON", 200))        # rounds of the newcomer design (B3)
    print(f"SYNTHETIC world, {seeds} seeds. Headline numbers per mechanism (95% intervals; 'zero' = the attack pays at any "
          "value of a fraudulent interaction, 'never' = the ring is not selected).")
    # the second toy admits only identities with a fact: the B2 line "honest newcomers not listed" shows what that costs
    for name in ("in_degree", "in_degree_admit"):
        show(benchmark(name, kind="playground", seeds=seeds, horizon=horizon, nproc=nproc))
