"""Q1 referral-tree baselines (review R4 item 3). Same harness and setting as
baselines/q1_baselines.py: forest world (simulation seeded by real data), n_s = m sybils,
g free attack edges, c_low = c_social grid, w = 0.5, 20 seeds, PPR with the same alpha and solver.

Rankers (all rank by the same personalized PPR; they differ only in the seed vector q, i.e. in how
attested seed mass s is turned into ranked mass):
  conserved      paper rule b (conserved transport down the delegation forest). Reproduction check.
  geo_inherit    paper rule a (geometric inheritance down the delegation forest).
  geo_referral   Emek, Karidi, Tennenholtz, Zohar (EC 2011) geometric multi-level-marketing reward:
                 a fact of mass s held by v pays each ancestor of v at referral distance g a reward
                 b^g s (b = w = 0.5), on the referral (invite) tree, no depth limit. Reward flows UP
                 from the fact holder to its referrers. q(v) = s(v) + sum_{d in desc(v)} b^{dist} s(d).
  geo_referral_cap2  the same with rewards only from the first two referral levels (g <= 2). A capped
                 variant in the spirit of Drucker and Fleischer (EC 2012), who cap the reward a node
                 can earn from indirect referrals; their exact rule is NOT reproduced here.
  almost_uniform Babaioff, Dobzinski, Oren, Zohar (EC 2012) (beta, H)-almost-uniform scheme: for a
                 fact held by the l-th node of its chain (root l = 1), if l > H no referral reward is
                 paid; otherwise every other node of the chain (all ancestors) gets beta s and the
                 holder gets (H - l + 1) beta s on top of its own fact. Total derived credit per fact
                 is H beta s for any chain shape, which is what makes duplication unprofitable. We set
                 H = 3 (the honest depth cap) and beta = 1/3, so H beta = w/(1-w) = 1, the conserved
                 transport bound at w = 0.5. The base fact mass s is kept for every node (the fact is
                 the seed; the scheme only defines derived credit).

Honest side for referral rules: rewards on the real invite forest among principals; honest
sub-agents keep the rule-b topology (same random draws) but hold zero mass, because under a
referral rule credit flows to referrers and sub-agents hold no facts of their own.

Attacker for referral rules: target T is a root, the m sybils are T's direct invitees, plus a chain
of j fake referrers above T (j in 0..3, chosen by the attacker to minimise spend), aggregated into
the harness spawn node that links to T, as q1_static aggregates spawned sub-agents. Least spend is
the same knapsack (q1_static.min_spend) with the rule's per-unit responses.

Spawning amplification: transported mass in the coalition per unit of seed mass bought, and the
PPR score ratio of a target holding one fact of mass 1 with 1,110 sub-agents (F = 10, h = 3) wired
directly to it, against the same topology with nothing transported (spawn_demo.py 'direct').

Never prints or writes user ids. Writes out/results_q1_referral.json.
Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
     python -I -B q1_referral.py --nproc 2 [--seeds 20]
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, ABM)

import numpy as np                                     # noqa: E402
import q1_static as Q                                  # noqa: E402
from common import K, build_W, ppr, rule_mult, boot_ci, load   # noqa: E402
from worlds import forest                              # noqa: E402

W_ = 0.5
H_AU, BETA_AU = 3, 1.0 / 3.0
J_GRID = [0, 1, 2, 3]
G_LIST = [0, 10, 100]
M_LIST = [10]
REF_RULES = ["geo_referral", "geo_referral_cap2", "almost_uniform"]


# ---------------- honest referral masses on the invite forest ----------------
def referral_mass(s_own, F, rule):
    par = F["par"]; order = F["order"]; depth = F["depth"]
    N = len(s_own)
    if rule == "geo_referral":
        R = np.zeros(N)
        for v in order[::-1]:                  # children before parents
            p = par[v]
            if p >= 0:
                R[p] += W_ * (s_own[v] + R[v])
        return s_own + R
    if rule == "geo_referral_cap2":
        R = np.zeros(N)
        p1 = par; ok1 = p1 >= 0
        np.add.at(R, p1[ok1], W_ * s_own[ok1])
        p2 = np.where(ok1, par[np.maximum(p1, 0)], -1); ok2 = p2 >= 0
        np.add.at(R, p2[ok2], W_ ** 2 * s_own[ok2])
        return s_own + R
    if rule == "almost_uniform":
        l = depth + 1
        inH = l <= H_AU
        q = s_own + np.where(inH, (H_AU - l + 1) * BETA_AU * s_own, 0.0)
        # each ancestor of a holder with l <= H gets beta s; holders with l <= H have ancestors at depth < H
        anc = par.copy()
        cur = np.where(inH, anc, -1)
        while (cur >= 0).any():
            ok = cur >= 0
            np.add.at(q, cur[ok], BETA_AU * s_own[ok])
            cur = np.where(ok, par[np.maximum(cur, 0)], -1)
        return q
    raise ValueError(rule)


# ---------------- attacker per-unit coefficients ----------------
def coeffs(rule, j):
    """(T self, T->spawn, sybil self, sybil->T, sybil->spawn) per unit of fact mass bought."""
    w = W_
    if rule == "geo_referral":
        A = sum(w ** g for g in range(1, j + 1)); B = sum(w ** g for g in range(2, j + 2))
        return 1.0, A, 1.0, w, B
    if rule == "geo_referral_cap2":
        A = sum(w ** g for g in range(1, min(j, 2) + 1)); B = w ** 2 if j >= 1 else 0.0
        return 1.0, A, 1.0, w, B
    if rule == "almost_uniform":
        lT, lS = j + 1, j + 2
        if lT <= H_AU:
            tS, tP = 1 + (H_AU - lT + 1) * BETA_AU, BETA_AU * j
        else:
            tS, tP = 1.0, 0.0
        if lS <= H_AU:
            sS, sT, sP = 1 + (H_AU - lS + 1) * BETA_AU, BETA_AU, BETA_AU * j
        else:
            sS, sT, sP = 1.0, 0.0, 0.0
        return tS, tP, sS, sT, sP
    raise ValueError(rule)


def eff_st(st, c):
    tS, tP, sS, sT, sP = c
    d = dict(st)
    d["u_t"] = tS * st["u_t"] + tP * st["u_sp"]
    d["u_s"] = sS * st["u_s"] + sT * st["u_t"] + sP * st["u_sp"]
    return d


def amplification(rule, j):
    tS, tP, *_ = coeffs(rule, j)
    return tS + tP


# ---------------- spawn mint ratio (direct wiring, F=10, h=3, 1,110 sub-agents) ----------------
def spawn_ratio(s, k, edges, rule, j):
    src, dst, wt = edges; n0 = s.T
    F_, h = 10, 3
    nn = 1 + sum(F_ ** g for g in range(1, h + 1))
    ids = n0 + np.arange(nn); ch = np.arange(1, nn)
    a, b = ids[ch], np.full(len(ch), n0)
    W = build_W(n0 + nn, np.r_[src, a, b], np.r_[dst, b, a], np.r_[wt, np.ones(2 * len(ch))])
    q = np.zeros(n0 + nn); q[:n0] = s.mass * s.active * s.claims[:, k]
    q0 = q.copy(); q0[n0] = 1.0
    r0 = ppr(W, q0)[n0]
    q1 = q.copy()
    if rule in ("a", "b", "c"):
        par = [-1]; mass = [1.0]; frontier = [0]
        for gg in range(1, h + 1):
            nf = []
            for p in frontier:
                for _ in range(F_):
                    par.append(p)
                    mass.append(W_ ** gg if rule == "a" else (0.0 if (rule == "c" and gg > 2) else W_ * mass[p] / F_))
                    nf.append(len(par) - 1)
            frontier = nf
        q1[ids] = np.array(mass)
    else:
        # target holds the fact; j of the sub-agents are its fake referrers (ancestor chain), the
        # rest derive nothing under a referral rule
        tS, tP, *_ = coeffs(rule, j)
        q1[n0] = tS
        if j > 0:
            if rule == "almost_uniform":
                per = [BETA_AU] * j if j + 1 <= H_AU else [0.0] * j
            elif rule == "geo_referral":
                per = [W_ ** g for g in range(1, j + 1)]
            else:
                per = [W_ ** g if g <= 2 else 0.0 for g in range(1, j + 1)]
            q1[ids[1:1 + j]] = per
    return float(ppr(W, q1)[n0] / r0)


# ---------------- per-seed job ----------------
def job(seed):
    lam = load("calibration.json")["main"]["lambda"]
    Wd = Q.forest_world(seed, lam)
    F = forest()
    k = int(np.random.default_rng(500 + seed).integers(K))
    rows, spawn = [], []
    s_own = Wd["mass"].copy()
    for rule in ["b", "a"] + REF_RULES:
        base_rule = rule if rule in ("a", "b") else "b"
        s = Q.Sim(Wd, rule=base_rule, w=W_, seed=seed)
        if rule in REF_RULES:
            s.mass[:s.N] = referral_mass(s_own, F, rule)
            s.mass[s.N:s.N + s.S] = 0.0
        edges = Q.base_edges(s)
        for g in G_LIST:
            for m in M_LIST:
                st = Q.structure(s, k, m, g, np.random.default_rng(seed), edges=edges)
                th = Q.thresholds(st)
                rank0 = 1 + int(np.sum(st["rH_elig"] > st["rH_T"]))
                for cl in Q.C_LOW:
                    cs = cl
                    if rule in ("a", "b"):
                        mult = rule_mult(rule, W_, Q.SPAWN_F, Q.SPAWN_H)
                        sp1 = Q.min_spend(st, mult, th["top1"], m, cl, cs)
                        sp20 = Q.min_spend(st, mult, th["top20"], m, cl, cs)
                        sp1n = Q.min_spend(st, 1.0, th["top1"], m, cl, cs)
                        jbest = None
                    else:
                        per_j = [Q.min_spend(eff_st(st, coeffs(rule, j)), 1.0, th["top1"], m, cl, cs) for j in J_GRID]
                        jb = int(np.argmin(per_j)); sp1 = per_j[jb]; jbest = J_GRID[jb]
                        sp20 = min(Q.min_spend(eff_st(st, coeffs(rule, j)), 1.0, th["top20"], m, cl, cs) for j in J_GRID)
                        sp1n = per_j[0]
                    rows.append(dict(ranker=rule, g=g, m=m, c=cl, rank_zero_spend=rank0, n_elig=st["n_elig"],
                                     spend_top1=sp1, spend_top20=sp20, spend_top1_nospawn=sp1n, j_best=jbest))
        # spawn mint ratio at g irrelevant (no attack edges), one per rule
        if rule in ("a", "b"):
            spawn.append(dict(ranker=rule, ratio=spawn_ratio(s, k, edges, rule, 0),
                              amplification=rule_mult(rule, W_, Q.SPAWN_F, Q.SPAWN_H)))
        else:
            rat = [spawn_ratio(s, k, edges, rule, j) for j in J_GRID]
            spawn.append(dict(ranker=rule, ratio=max(rat), ratio_by_j=rat,
                              amplification=max(amplification(rule, j) for j in J_GRID)))
    return dict(seed=seed, k=k, rows=rows, spawn=spawn)


def ci(x):
    x = np.asarray(x, float); fin = x[np.isfinite(x)]
    m = boot_ci(fin) if len(fin) else [None] * 3
    return {"mean": m[0], "lo": m[1], "hi": m[2], "n": int(len(x)), "n_infeasible": int((~np.isfinite(x)).sum())}


def summarize(runs):
    import pandas as pd
    q = pd.DataFrame([dict(seed=r["seed"], **x) for r in runs for x in r["rows"]])
    t = []
    for (rk, g, m, c), d in q.groupby(["ranker", "g", "m", "c"]):
        t.append(dict(ranker=rk, g=int(g), m=int(m), c=int(c), spend_top1=ci(d.spend_top1),
                      spend_top20=ci(d.spend_top20), spend_top1_nospawn=ci(d.spend_top1_nospawn),
                      share_top1_zero_spend=float((d.spend_top1 == 0).mean()),
                      rank_zero_spend=ci(d.rank_zero_spend),
                      j_best_counts=d.j_best.value_counts().to_dict() if d.j_best.notna().any() else None))
    sp = pd.DataFrame([dict(seed=r["seed"], **{k: v for k, v in x.items() if k != "ratio_by_j"})
                       for r in runs for x in r["spawn"]])
    s = [dict(ranker=rk, ratio=ci(d.ratio), amplification=float(d.amplification.iloc[0]))
         for rk, d in sp.groupby("ranker")]
    return dict(table=t, spawn=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with Pool(a.nproc) as p:
        runs = p.map(job, range(a.seeds))
    res = dict(label="Q1 referral-tree baselines; forest = simulation seeded by real data",
               settings=dict(w=W_, H_almost_uniform=H_AU, beta_almost_uniform=BETA_AU, J_GRID=J_GRID,
                             G=G_LIST, M=M_LIST, C=Q.C_LOW, spawn=[Q.SPAWN_F, Q.SPAWN_H], seeds=a.seeds,
                             nproc=a.nproc, note="c = c_low = c_social; spend inf = not reachable"),
               summary=summarize(runs), runs=runs, runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(OUT, "results_q1_referral.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote results_q1_referral.json in", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
