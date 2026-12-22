# %% [markdown]
# # rep-bench demo: one thing conserved transport does, and how to score a new mechanism
#
# Everything here runs on the public synthetic graph (`data/synthetic/`); every number is SYNTHETIC.
# About three minutes on a laptop with one process.
#
# 1. **Spawning sub-agents.** An agent can spawn sub-agents at no cost. If each sub-agent inherits a share of its
#    delegator's attested mass on top of what the delegator keeps (geometric inheritance), spawning mints standing.
#    Under conserved transport the delegator's mass is split among its sub-agents, so spawning moves standing and does
#    not create it. We measure how much a target's score grows when it spawns 1,110 sub-agents that all link back to
#    it, against the same graph with the sub-agents holding no mass.
# 2. **Adding a mechanism.** A new mechanism is one class with a `score` method; the benchmark prices it with the
#    same black-box attacker as every other mechanism and puts it next to the published scorecard.

# %%
import os, sys, json, time
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "examples" else os.getcwd()
sys.path[:0] = [ROOT, os.path.join(ROOT, "core")]
from common import K, build_W, ppr
from worlds import playground_world
from sim import Sim
from q1_static import base_edges


# %% [markdown]
# ## 1. Spawning sub-agents: minted standing under geometric inheritance, none under conserved transport
#
# The target holds one fact of mass 1 and spawns a tree with fan-out F and depth h (F = 10, h = 3: 1,110 sub-agents),
# every sub-agent linked to and from the target, the wiring that helps the target most. Geometric inheritance gives the
# sub-agent at depth g mass 0.5^g each; conserved transport gives each child half of its parent's mass split among
# its F siblings. The ratio is the target's personalized PageRank with the sub-agents' masses against the same graph
# with those masses set to zero. Five seeds of the synthetic world, one intent each.

# %%
def spawn_tree(rule, F, h, w=0.5):
    par, mass, frontier = [-1], [1.0], [0]
    for g in range(1, h + 1):
        nxt = []
        for a in frontier:
            for _ in range(F):
                par.append(a)
                mass.append(w ** g if rule == "geometric" else w * mass[a] / F)
                nxt.append(len(par) - 1)
        frontier = nxt
    return np.array(par), np.array(mass)


def mint_ratio(seed, rule, F=10, h=3):
    s = Sim(playground_world(seed), rule="b", w=0.5, seed=seed)
    k = int(np.random.default_rng(500 + seed).integers(K))
    src, dst, wt = base_edges(s); n0 = s.T
    q0 = s.mass * s.active * s.claims[:, k]
    par, mass = spawn_tree(rule, F, h)
    ids = n0 + np.arange(len(par)); ch = np.arange(1, len(par))
    a, b = ids[ch], np.full(len(ch), n0)
    W = build_W(n0 + len(par), np.r_[src, a, b], np.r_[dst, b, a], np.r_[wt, np.ones(2 * len(ch))])
    q = np.zeros(n0 + len(par)); q[:n0] = q0; q[ids] = mass
    with_mass = ppr(W, q)[n0]
    q[ids[1:]] = 0
    return with_mass / ppr(W, q)[n0]


t0 = time.time()
rows = []
for rule in ("geometric", "conserved"):
    for F, h in ((2, 2), (5, 2), (10, 3)):
        r = [mint_ratio(seed, rule, F, h) for seed in range(5)]
        rows.append(dict(rule=rule, F=F, h=h, sub_agents=sum(F ** g for g in range(1, h + 1)),
                         score_multiplier=f"{np.mean(r):.2f} (min {np.min(r):.2f}, max {np.max(r):.2f})"))
print(f"SYNTHETIC, {time.time() - t0:.0f} s")
pd.DataFrame(rows)

# %% [markdown]
# Under geometric inheritance the multiplier grows with the number of sub-agents; under conserved transport the
# total mass of the tree is bounded by the target's own, so it does not. This is the property the paper's B2 builds
# on (Section 2 and the transport lemma). It bounds amplification by spawning; it does not bound profit, which the
# benchmark prices separately.

# %% [markdown]
# ## 2. Adding a mechanism and scoring it
#
# A toy mechanism: rank providers by the share of their logged interactions that succeeded (a smoothed success rate),
# and list only providers that hold at least one attested fact. The benchmark runs B1 (does the score predict success?),
# B2 (break-even of a colluding ring against the black-box attacker, and the share of honest newcomers not listed) and
# B3 (does a better newcomer surface without exploration?). Two seeds and a short horizon keep it quick, so the intervals
# are wide; the published scorecard uses 20 seeds.

# %%
from plugin import Mechanism, Purchasables, register
from plugin.bench import benchmark, headline


@register("success_rate_admit", label="smoothed success rate, one fact to be listed (demo)")
class SuccessRate(Mechanism):
    purchasables = Purchasables(facts=True, stake=None, wash=True)

    def score(self, view, intent):
        n, s = view.provider_counts()
        return (s + 1.0) / (n + 2.0)

    def admit(self, view, intent):
        return view.facts > 0


t0 = time.time()
row = benchmark("success_rate_admit", kind="playground", seeds=2, horizon=60, nproc=1)
print(f"SYNTHETIC, 2 seeds, {time.time() - t0:.0f} s")
{k: (v if isinstance(v, str) else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]") for k, v in headline(row).items()}

# %% [markdown]
# For comparison, the published synthetic scorecard (20 seeds), from `results/paper_tables/scorecardpublic.csv`:

# %%
pd.read_csv(os.path.join(ROOT, "results", "paper_tables", "scorecardpublic.csv"), header=1)
