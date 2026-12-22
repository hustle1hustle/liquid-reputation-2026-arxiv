#!/usr/bin/env python3
"""Smoke check, simulation seeded by real data: how the wiring of the attacker's spawned sub-agents changes
the minimum spend of Table tab:q1sim (fanout-normalized delegation, w = 1/2, n_s = 10, g = 10,
c_low = c_social = 10, F = 10, h = 3).

The harness merges the 1,110 sub-agents into one node that carries their summed seed mass and has a single
directed edge to the target (rep-bench core/q1_static.py structure, core/sim.py add_coalition). That merge is
exact for sub-agents that each link only to the target (check_walk_delegation.py, C1-C2). Honest sub-agents
are instead joined to their delegator by symmetric delegation edges. This script solves the same attack with
the merged node expanded in three ways and reports the minimum spend to the top 1% and the top 20:

  merged    the harness convention (reproduces the harness numbers for these seeds)
  tree      the complete F = 10, h = 3 tree below the target, symmetric delegation edges
  direct    every sub-agent joined to the target by a symmetric edge

Honest scores, hence the rank thresholds, are the same in all three: no edge leaves the coalition.
Needs the rep-bench harness and the pseudonymized forest:

    REP_BENCH_CORE=.../rep-bench/core REP_BENCH_DATA_DIR=.../graphs/rep_web \
        python check_spawn_wiring.py [n_seeds]

Prints aggregates only.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.environ["REP_BENCH_CORE"])
from common import *                       # noqa: E402,F401
from worlds import forest_world            # noqa: E402
from sim import Sim                         # noqa: E402
from q1_static import base_edges, thresholds, min_spend   # noqa: E402

F_, H_, W_, M_, G_, C_ = 10, 3, 0.5, 10, 10, 10


def tree_masses():
    par = [-1]; mass = [1.0]; frontier = [0]
    for _ in range(H_):
        nf = []
        for a in frontier:
            for _ in range(F_):
                par.append(a); mass.append(W_ * mass[a] / F_); nf.append(len(par) - 1)
        frontier = nf
    return np.array(par), np.array(mass)


def structure_wired(s, k, rng, edges, wiring):
    """As q1_static.structure with m = M_, g = G_, but with the spawn block expanded per `wiring`."""
    src, dst, wt = edges
    n0 = s.T; T = n0; syb = np.arange(n0 + 1, n0 + 1 + M_)
    par, mass = tree_masses(); nsub = len(par) - 1
    sub_w = mass[1:] / mass[1:].sum()                 # unit total spawned mass, in the rule's proportions
    if wiring == "merged":
        blk = np.array([n0 + 1 + M_]); n = n0 + M_ + 2
        bs, bd, bq = blk, np.array([T]), np.array([1.0])
    else:
        blk = n0 + 1 + M_ + np.arange(nsub); n = n0 + 1 + M_ + nsub
        if wiring == "tree":
            ids = np.r_[T, blk]; ch = np.arange(1, nsub + 1)
            bs = np.r_[ids[ch], ids[par[ch]]]; bd = np.r_[ids[par[ch]], ids[ch]]
        else:  # direct
            bs = np.r_[blk, np.full(nsub, T)]; bd = np.r_[np.full(nsub, T), blk]
        bq = sub_w
    es = [syb, np.full(M_, T), bs]; ed = [np.full(M_, T), syb, bd]
    hon = rng.permutation(s.N)[:G_]; es.append(hon); ed.append(syb[np.arange(G_) % M_])
    es = np.concatenate([np.asarray(x, int) for x in es]); ed = np.concatenate([np.asarray(x, int) for x in ed])
    W = build_W(n, np.r_[src, es], np.r_[dst, ed], np.r_[wt, np.ones(len(es))])
    qh = np.zeros(n); qh[:n0] = s.mass * s.active * s.claims[:, k]
    elig = np.nonzero(s.provider[:n0] & s.active[:n0] & s.claims[:n0, k])[0]
    rH = ppr(W, qh)
    out = dict(rH_elig=np.sort(rH[elig])[::-1], rH_T=rH[T], n_elig=len(elig))

    def unit(nodes, wts):
        q = np.zeros(n); q[nodes] = wts; return ppr(W, q)[T]
    out["u_t"] = unit([T], [1.0])
    out["u_s"] = unit(syb, np.ones(M_)) / M_
    out["u_sp"] = unit(blk, bq)
    return out


def job(seed):
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam)
    k = int(np.random.default_rng(500 + seed).integers(K))
    s = Sim(Wd, rule="b", w=W_, seed=seed)
    edges = base_edges(s)
    mult = rule_mult("b", W_, F_, H_)
    res = {}
    for wiring in ("merged", "tree", "direct"):
        st = structure_wired(s, k, np.random.default_rng(seed), edges, wiring)
        th = thresholds(st)
        res[wiring] = (min_spend(st, mult, th["top1"], M_, C_, C_), min_spend(st, mult, th["top20"], M_, C_, C_),
                       st["u_sp"] / max(st["u_t"], 1e-300))
    return res


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    rows = [job(sd) for sd in range(n)]
    print("seeds 0..%d, fanout-normalized delegation, w = 0.5, n_s = 10, g = 10, c = 10; "
          "mean and 95%% bootstrap interval (boot_ci of the harness)" % (n - 1))
    for wiring in ("merged", "tree", "direct"):
        a = np.array([r[wiring] for r in rows])
        t1, t20 = boot_ci(a[:, 0]), boot_ci(a[:, 1])
        print("%-7s top 1%%: %.1f [%.1f, %.1f]   top 20: %.1f [%.1f, %.1f]   spawn unit / target unit %.3f"
              % (wiring, *t1, *t20, a[:, 2].mean()))
