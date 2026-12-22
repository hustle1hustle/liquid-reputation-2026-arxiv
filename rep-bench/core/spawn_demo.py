"""Spawn demonstration on the forest (simulation seeded by real data): does spawning sub-agents mint
standing? The target holds one lt_100 proof (mass 1) and spawns an explicit sub-agent tree.
To separate minting from topology, each tree is solved twice: with the rule's sub-agent masses
(minted) and with all sub-agent masses set to 0 (same topology, nothing minted).
Two topologies: 'tree' (sub-agents link to their delegator, symmetric) and 'direct' (every sub-agent
links to the target and the target links back, the attacker-optimal wiring)."""
import numpy as np, time
from multiprocessing import Pool
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from worlds import *
from sim import Sim
from q1_static import base_edges


def tree(rule, F_, h, w=0.5):
    par = [-1]; mass = [1.0]; frontier = [0]
    for gg in range(1, h + 1):
        nf = []
        for a in frontier:
            for _ in range(F_):
                par.append(a)
                if rule == "a":
                    mass.append(w ** gg)
                else:
                    mass.append(0.0 if (rule == "c" and gg > 2) else w * mass[a] / F_)
                nf.append(len(par) - 1)
        frontier = nf
    return np.array(par), np.array(mass)


def job(seed):
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam)
    s = Sim(Wd, rule="b", w=0.5, seed=seed)
    k = int(np.random.default_rng(500 + seed).integers(K))
    src, dst, wt = base_edges(s); n0 = s.T
    elig = np.nonzero(s.provider[:n0] & s.active[:n0] & s.claims[:n0, k])[0]
    q0 = s.mass * s.active * s.claims[:, k]
    out = []
    for topo in ["tree", "direct"]:
        for rule in "abc":
            for F_ in [1, 2, 5, 10]:
                for h in [0, 1, 2, 3, 4]:
                    par, mass = tree(rule, F_, h)
                    nn = len(par); ids = n0 + np.arange(nn); ch = np.arange(1, nn)
                    if topo == "tree":
                        a, b = ids[ch], ids[par[ch]]
                    else:
                        a, b = ids[ch], np.full(len(ch), n0)
                    W = build_W(n0 + nn, np.r_[src, a, b], np.r_[dst, b, a], np.r_[wt, np.ones(2 * len(ch))])
                    q = np.zeros(n0 + nn); q[:n0] = q0; q[ids] = mass
                    r = ppr(W, q); rT = r[n0]
                    q2 = q.copy(); q2[ids[1:]] = 0
                    rT0 = ppr(W, q2)[n0]
                    out.append(dict(topo=topo, rule=rule, F=F_, h=h, n_sub=nn - 1, total_mass=float(mass.sum()),
                                    rT=float(rT), rT_nomint=float(rT0), mint_ratio=float(rT / rT0),
                                    rank=1 + int(np.sum(r[elig] > rT)), n_elig=len(elig)))
    return dict(seed=seed, k=k, rows=out)


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", 3))) as p:
        res = p.map(job, range(int(os.environ.get("ABM_SEEDS", 20))))
    dump("raw_spawn_forest.json", {"label": "simulation seeded by real data", "runs": res})
    print("done", time.time() - t0)
