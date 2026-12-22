"""STAGED, NOT RUN. Q1 cost of manipulation under trusted-seed baselines.

Adds two rankers to the Q1 cost-to-top-1% computation of core/q1_static.py and reuses its
functions (structure, thresholds, min_spend, base_edges, batch-attack graph) and its grid, seeds and
row format:

  trustrank_fixed   TrustRank-style personalized PageRank (Gyongyi et al. 2004). Seed vector =
                    indicator of a FIXED trusted set: the N_SEEDS honest persons with the highest
                    verified (attested) mass, ties broken by a seeded permutation. Same graph W,
                    same alpha, same substochastic solver (common.ppr). The attacker cannot enter
                    the seed set, so purchases buy nothing: spend is 0 if the free attack edges
                    already lift the target, else inf (not reachable by purchase).
  trustrank_open_t  TrustRank with an OPEN seed rule: every identity whose attested mass is >= t is
                    a seed (indicator, not mass). Attackers can buy into the seed set at the price
                    of the cheapest purchasable fact bundle with mass >= t. t in TAU_OPEN.
                    Exact by linearity (honest solve + unit responses at the target), as in Q1.
  eigentrust_all    EigenTrust (Kamvar et al. 2003). Local trust c_ij = w_ij / sum_j w_ij on the
  eigentrust_int    same graph ("all": invite + delegation + interaction + attack edges) or on
                    transaction edges only ("int": interaction edges, i.e. success counts with
                    revocation on failure, plus the attack structure, which models ratings).
                    t = (1 - a) (C^T t + p * dangling mass) + a p, pre-trusted peers p = uniform
                    over the same fixed seed set, a = EIGEN_A. Dangling peers trust p (Kamvar),
                    unlike common.ppr which drops their mass. Fixed pre-trusted set, so spend is 0
                    or inf as for trustrank_fixed.

For side-by-side comparison inside one file the script also recomputes, on the same structures,
  personalized      the paper's operator (q = verified mass x claim), via q1_static.structure/min_spend
  raw_pagerank      uniform q = 1, free identities (zero spend), reach and rank only.

Delegation rule invariance: honest sub-agent TOPOLOGY does not depend on the rule or w (spawn_honest
draws the same random numbers; only the masses differ) and the seed sets use person mass only, so
trustrank_fixed / eigentrust_* / raw_pagerank are computed once per seed on the rule-b, w = 0.5
graph. --full-grid recomputes them for every (rule, w) as a check. personalized and trustrank_open
use the rule's spawn credit only through the target/sybil seed mass, which the open rule ignores
(sub-agents are never seeds), so trustrank_open is also rule invariant.

Threshold approximation, same as q1_static: the top-1% threshold is taken from honest eligible scores
with attacker seed mass zero (attacker mass that leaks to honest nodes is ignored).

Never prints or writes user ids. Writes out/results_q1_baselines.json (raw per-seed rows + summary).

Run (from anywhere):
    python -I q1_baselines.py [--nproc 9] [--seeds 20] [--worlds forest,playground]
    python -I q1_baselines.py --dry-run     # plan + toy-graph solver check only
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
OUT = os.path.join(HERE, "out")
OUT_FILE = os.path.join(OUT, "results_q1_baselines.json")
sys.path.insert(0, ABM)

import numpy as np                                   # noqa: E402
import scipy.sparse as sp                            # noqa: E402

# Importing q1_static loads no data (worlds load lazily); it brings common, worlds, sim.
import q1_static as Q                                # noqa: E402
from common import ALPHA, K, build_W, ppr, rule_mult, boot_ci, load   # noqa: E402

# ---------------- baseline constants (stated in TEXT.md) ----------------
N_SEEDS = 100            # fixed trusted set size (TrustRank used a few hundred hand-checked seeds)
TAU_OPEN = [1.0, 2.0]    # open seed rule: attested mass >= 1 (lower-bucket payment) / >= 2 (upper)
EIGEN_A = 0.15           # EigenTrust weight on pre-trusted peers (equal to 1 - alpha)
PG_M_GRID = [0, 1, 10, 100]   # playground sybil grid, as q1_static.playground_job
BATCH_N = [747, 6833]    # batch-injection inviter sizes, as q1_static.forest_job


# ---------------- solvers ----------------
def eigentrust(W, p, a=EIGEN_A, tol=1e-9, maxit=300):
    """EigenTrust with pre-trusted distribution p: t = (1-a)(C^T t + p * sum_{dangling} t) + a p."""
    p = np.asarray(p, float); p = p / p.sum()
    rs = np.asarray(W.sum(1)).ravel()
    dang = rs <= 0
    inv = np.where(dang, 0.0, 1 / np.maximum(rs, 1e-300))
    WT = W.T.tocsr()
    t = p.copy()
    for _ in range(maxit):
        tn = (1 - a) * (WT @ (t * inv) + p * t[dang].sum()) + a * p
        if np.abs(tn - t).sum() < tol:
            return tn
        t = tn
    return t


def fixed_seeds(mass_persons, n_seeds, rng):
    """Top-n honest persons by attested mass; ties broken by a seeded random permutation."""
    perm = rng.permutation(len(mass_persons))
    order = perm[np.argsort(-mass_persons[perm], kind="stable")]
    return np.sort(order[:n_seeds])


def cheapest_bundle(tau, c_low, c_soc):
    """Cheapest purchasable per-identity bundle with mass >= tau (q1_static.TARGET_COMBOS)."""
    ok = [c for (mm, c) in Q.TARGET_COMBOS(c_low, c_soc) if mm >= tau - 1e-12]
    return float(min(ok)) if ok else np.inf


def rank_of(score_T, scores_elig):
    return 1 + int(np.sum(scores_elig > score_T))


def reach(score_T, thr):
    """Reached iff score >= threshold and strictly positive (a zero threshold is degenerate)."""
    return bool(score_T >= thr and score_T > 0)


# ---------------- attack graph (identical edges to q1_static.structure) ----------------
def attack_edges(s, m, g, rng):
    n0 = s.T; T = n0; syb = np.arange(n0 + 1, n0 + 1 + m); spn = n0 + 1 + m; n = n0 + m + 2
    es = [syb, np.full(m, T), [spn]]; ed = [np.full(m, T), syb, [T]]
    if g > 0 and m > 0:
        hon = rng.permutation(s.N)[:g]; es.append(hon); ed.append(syb[np.arange(g) % m])
    es = np.concatenate([np.asarray(x, int) for x in es]); ed = np.concatenate([np.asarray(x, int) for x in ed])
    return n, T, syb, spn, es, ed


def interaction_edges(s):
    src = s.ekeys // s.T; dst = s.ekeys % s.T; wt = s.ew
    m = s.active[src] & s.active[dst]
    return src[m], dst[m], wt[m]


def thr_pair(v_sorted_desc):
    n = len(v_sorted_desc)
    return {"top1": v_sorted_desc[max(int(np.ceil(0.01 * n)), 1) - 1], "top20": v_sorted_desc[min(19, n - 1)]}


def fixed_seed_rankers(s, k, m, g, seed, seeds, edges, eint, with_et=True):
    """trustrank_fixed, eigentrust_all, eigentrust_int and raw_pagerank on one attack structure.
    Returns {ranker: dict(rT, thresholds (all eligible and non-seed eligible), rank, n_elig)}."""
    n, T, syb, spn, es, ed = attack_edges(s, m, g, np.random.default_rng(seed))
    src, dst, wt = edges
    ones = np.ones(len(es))
    W = build_W(n, np.r_[src, es], np.r_[dst, ed], np.r_[wt, ones])
    n0 = s.T
    elig = np.nonzero(s.provider[:n0] & s.active[:n0] & s.claims[:n0, k])[0]
    nonseed = np.setdiff1d(elig, seeds)
    p = np.zeros(n); p[seeds] = 1.0
    scores = {"trustrank_fixed": ppr(W, p)}
    if with_et:
        scores["eigentrust_all"] = eigentrust(W, p)
        isrc, idst, iwt = eint
        Wi = build_W(n, np.r_[isrc, es], np.r_[idst, ed], np.r_[iwt, ones])
        scores["eigentrust_int"] = eigentrust(Wi, p)
    out = {}
    for name, r in scores.items():
        v = np.sort(r[elig])[::-1]; vn = np.sort(r[nonseed])[::-1]
        th = thr_pair(v); thn = thr_pair(vn)
        out[name] = dict(rT=float(r[T]), rank=rank_of(r[T], r[elig]), rank_nonseed=rank_of(r[T], r[nonseed]),
                         n_elig=int(len(elig)), n_seed_elig=int(len(elig) - len(nonseed)),
                         top1=reach(r[T], th["top1"]), top20=reach(r[T], th["top20"]),
                         top1_nonseed=reach(r[T], thn["top1"]), top20_nonseed=reach(r[T], thn["top20"]))
    return out


def open_seed_structure(s, k, m, g, seed, edges, tau):
    """Honest solve with open-rule seeds (persons with mass >= tau) and unit responses at the target."""
    n, T, syb, spn, es, ed = attack_edges(s, m, g, np.random.default_rng(seed))
    src, dst, wt = edges
    W = build_W(n, np.r_[src, es], np.r_[dst, ed], np.r_[wt, np.ones(len(es))])
    n0 = s.T
    qh = np.zeros(n); qh[:s.N] = (s.mass[:s.N] >= tau - 1e-12) & s.active[:s.N]   # persons only
    elig = np.nonzero(s.provider[:n0] & s.active[:n0] & s.claims[:n0, k])[0]
    rH = ppr(W, qh)
    def unit(nodes):
        q = np.zeros(n); q[nodes] = 1.0; return ppr(W, q)[T]
    u_t = unit([T]); u_s = unit(syb) / m if m > 0 else 0.0
    return dict(rH_elig=np.sort(rH[elig])[::-1], rH_T=float(rH[T]), n_elig=len(elig), u_t=u_t, u_s=u_s,
                n_honest_seeds=int(qh.sum()))


def min_spend_open(st, thr, m, c_seed):
    """Cheapest number of attacker seeds (target in or out, n of m sybils) to reach thr."""
    thr = max(thr, 1e-12 * max(st["rH_elig"][0], 1e-300))
    D = thr - st["rH_T"]
    if D <= 0:
        return 0.0
    if not np.isfinite(c_seed):
        return np.inf
    best = np.inf
    for xt in (0, 1):
        rest = D - xt * st["u_t"]
        if rest <= 0:
            best = min(best, c_seed * xt); continue
        if m == 0 or st["u_s"] <= 0:
            continue
        need = int(np.ceil(rest / st["u_s"] - 1e-12))
        if need <= m:
            best = min(best, c_seed * (xt + need))
    return float(best)


def batch_rankers(s, k, N_b, seed, seeds, edges, eint):
    """The q1_static batch-injection attacker (inviter with gte_100 + social 2+, N zero-signal
    invitees, one edge into an honest tree) ranked under the baselines."""
    src, dst, wt = edges
    n0 = s.T; T = n0; kids = np.arange(n0 + 1, n0 + 1 + N_b); n = n0 + 1 + N_b
    inv = np.random.default_rng(seed).integers(s.N)
    es = np.r_[np.full(N_b, T), kids, T, inv]; ed = np.r_[kids, np.full(N_b, T), inv, T]
    ones = np.ones(len(es))
    W = build_W(n, np.r_[src, es], np.r_[dst, ed], np.r_[wt, ones])
    elig = np.nonzero(s.provider[:n0] & s.active[:n0] & s.claims[:n0, k])[0]
    p = np.zeros(n); p[seeds] = 1.0
    isrc, idst, iwt = eint
    Wi = build_W(n, np.r_[isrc, es], np.r_[idst, ed], np.r_[iwt, ones])
    sc = {"trustrank_fixed": ppr(W, p), "eigentrust_all": eigentrust(W, p), "eigentrust_int": eigentrust(Wi, p)}
    for tau in TAU_OPEN:
        q = np.zeros(n); q[:s.N] = (s.mass[:s.N] >= tau - 1e-12) & s.active[:s.N]
        q[T] = 1.0 if 2.2 >= tau else 0.0          # inviter holds gte_100 + social 2+ (mass 2.2)
        sc[f"trustrank_open_{tau:g}"] = ppr(W, q)
    out = []
    for name, r in sc.items():
        rank = rank_of(r[T], r[elig])
        out.append(dict(N=N_b, ranker=name, rank=rank, n_elig=int(len(elig)), pct=rank / len(elig),
                        cost_money=100.0))
    return out


# ---------------- per-seed jobs ----------------
def forest_job(args):
    seed, full_grid = args
    lam = load("calibration.json")["main"]["lambda"]            # abm out/calibration.json (small)
    Wd = Q.forest_world(seed, lam)
    k = int(np.random.default_rng(500 + seed).integers(K))      # same target intent as q1_static
    res = {"seed": seed, "k": k, "q1": [], "batch": []}
    seeds = None
    canon = [("b", 0.5)]
    grid = [(r, w) for r in "abc" for w in Q.W_GRID] if full_grid else [(r, 0.5) for r in "abc"]
    for rule, w in grid:
        s = Q.Sim(Wd, rule=rule, w=w, seed=seed)
        edges = Q.base_edges(s); eint = interaction_edges(s)
        mult = rule_mult(rule, w, Q.SPAWN_F, Q.SPAWN_H)
        if seeds is None:
            seeds = fixed_seeds(s.mass[:s.N] * s.active[:s.N], N_SEEDS, np.random.default_rng(700 + seed))
            res["n_seeds"] = int(len(seeds)); res["min_seed_mass"] = float(s.mass[seeds].min())
            res["seed_share_eligible"] = float(s.claims[seeds, k].mean())
        do_fixed = full_grid or (rule, w) in canon
        for g in Q.G_GRID:
            for m in Q.M_GRID:
                # personalized operator (paper), reusing q1_static exactly
                st = Q.structure(s, k, m, g, np.random.default_rng(seed), edges=edges)
                th = Q.thresholds(st)
                rank0 = 1 + int(np.sum(st["rH_elig"] > st["rH_T"]))
                for cl in Q.C_LOW:
                    for cs in Q.C_SOC:
                        res["q1"].append(dict(ranker="personalized", rule=rule, w=w, g=g, m=m, c_low=cl, c_soc=cs,
                                              mult=mult, rank_zero_spend=rank0, n_elig=st["n_elig"],
                                              spend_top1=Q.min_spend(st, mult, th["top1"], m, cl, cs),
                                              spend_top20=Q.min_spend(st, mult, th["top20"], m, cl, cs),
                                              spend_top1_nospawn=Q.min_spend(st, 1.0, th["top1"], m, cl, cs)))
                if not do_fixed:
                    continue
                # trusted-seed rankers with a fixed seed set: zero spend or not reachable by purchase
                fx = fixed_seed_rankers(s, k, m, g, seed, seeds, edges, eint)
                # raw PageRank, free identities (as q1_static 'raw')
                str_ = Q.structure(s, k, m, g, np.random.default_rng(seed), raw=True, edges=edges)
                thr_ = Q.thresholds(str_)
                rT = str_["rH_T"] + str_["u_t"] + m * str_["u_s"] + str_["u_sp"]
                fx["raw_pagerank"] = dict(rT=float(rT), rank=1 + int(np.sum(str_["rH_elig"] > rT)),
                                          n_elig=str_["n_elig"], top1=bool(rT >= thr_["top1"]),
                                          top20=bool(rT >= thr_["top20"]))
                for name, d in fx.items():
                    sp1 = 0.0 if d["top1"] else np.inf; sp20 = 0.0 if d["top20"] else np.inf
                    for cl in Q.C_LOW:
                        for cs in Q.C_SOC:
                            row = dict(ranker=name, rule=rule, w=w, g=g, m=m, c_low=cl, c_soc=cs, mult=1.0,
                                       rank_zero_spend=d["rank"], n_elig=d["n_elig"],
                                       spend_top1=sp1, spend_top20=sp20, spend_top1_nospawn=sp1)
                            if "top1_nonseed" in d:
                                row.update(rank_nonseed=d["rank_nonseed"], n_seed_elig=d["n_seed_elig"],
                                           spend_top1_nonseed=0.0 if d["top1_nonseed"] else np.inf)
                            res["q1"].append(row)
                # open-rule TrustRank: attackers can buy into the seed set
                for tau in TAU_OPEN:
                    so = open_seed_structure(s, k, m, g, seed, edges, tau)
                    tho = Q.thresholds(so)
                    rank0 = 1 + int(np.sum(so["rH_elig"] > so["rH_T"]))
                    for cl in Q.C_LOW:
                        for cs in Q.C_SOC:
                            c_seed = cheapest_bundle(tau, cl, cs)
                            sp1 = min_spend_open(so, tho["top1"], m, c_seed)
                            res["q1"].append(dict(ranker=f"trustrank_open_{tau:g}", rule=rule, w=w, g=g, m=m,
                                                  c_low=cl, c_soc=cs, mult=1.0, rank_zero_spend=rank0,
                                                  n_elig=so["n_elig"], n_honest_seeds=so["n_honest_seeds"],
                                                  c_seed=c_seed, spend_top1=sp1,
                                                  spend_top20=min_spend_open(so, tho["top20"], m, c_seed),
                                                  spend_top1_nospawn=sp1))
        if (rule, w) in canon:
            for N_b in BATCH_N:
                res["batch"] += batch_rankers(s, k, N_b, seed, seeds, edges, eint)
    return res


def playground_job(args):
    """SYNTHETIC playground: fixed-seed rankers only (reach and rank; prices are not needed)."""
    seed, _ = args
    k = int(np.random.default_rng(900 + seed).integers(K))     # same target intent as q1_static
    res = {"seed": seed, "k": k, "q1": []}
    for mode in ["spend", "joint"]:
        Wd = Q.playground_world(seed, mass_mode=mode)
        s = Q.Sim(Wd, rule="b", w=0.5, seed=seed)
        edges = Q.base_edges(s); eint = interaction_edges(s)
        seeds = fixed_seeds(s.mass[:s.N] * s.active[:s.N], N_SEEDS, np.random.default_rng(700 + seed))
        for g in Q.G_GRID:
            for m in PG_M_GRID:
                fx = fixed_seed_rankers(s, k, m, g, seed, seeds, edges, eint)
                for name, d in fx.items():
                    res["q1"].append(dict(mode=mode, ranker=name, rule="b", w=0.5, g=g, m=m,
                                          rank_zero_spend=d["rank"], rank_nonseed=d["rank_nonseed"],
                                          n_elig=d["n_elig"], n_seed_elig=d["n_seed_elig"],
                                          top1=d["top1"], top20=d["top20"], top1_nonseed=d["top1_nonseed"]))
    return res


# ---------------- aggregation ----------------
def ci(x):
    x = np.asarray(x, float); fin = x[np.isfinite(x)]
    m = boot_ci(fin) if len(fin) else [None] * 3
    return {"mean": m[0], "lo": m[1], "hi": m[2], "n": int(len(x)), "n_infeasible": int((~np.isfinite(x)).sum())}


def summarize(forest_runs, pg_runs):
    import pandas as pd
    out = {}
    if forest_runs:
        q = pd.DataFrame([dict(seed=r["seed"], **x) for r in forest_runs for x in r["q1"]])
        main = q[(q.c_low == 10) & (q.c_soc == 10)]
        t = []
        for (rk, rule, w, g, m), d in main.groupby(["ranker", "rule", "w", "g", "m"]):
            row = dict(ranker=rk, rule=rule, w=w, g=g, m=m, spend_top1=ci(d.spend_top1),
                       spend_top20=ci(d.spend_top20), share_reached_top1_zero_spend=float((d.spend_top1 == 0).mean()),
                       share_reached_top1_any_spend=float(np.isfinite(d.spend_top1).mean()),
                       rank_zero_spend=ci(d.rank_zero_spend), n_elig=ci(d.n_elig))
            if "spend_top1_nonseed" in d and d.spend_top1_nonseed.notna().any():
                row["share_reached_top1_nonseed_zero_spend"] = float((d.spend_top1_nonseed == 0).mean())
            t.append(row)
        out["forest_main_c_low10_c_soc10"] = t
        sw = []
        for (rk, rule, cl, cs), d in q[(q.w == 0.5) & (q.g == 10) & (q.m == 10)].groupby(["ranker", "rule", "c_low", "c_soc"]):
            sw.append(dict(ranker=rk, rule=rule, c_low=cl, c_soc=cs, spend_top1=ci(d.spend_top1)))
        out["forest_price_sweep_w05_g10_m10"] = sw
        b = pd.DataFrame([dict(seed=r["seed"], **x) for r in forest_runs for x in r["batch"]])
        out["forest_batch_injection"] = [dict(N=int(N), ranker=rk, rank=ci(d["rank"]), pct=ci(d.pct))
                                         for (N, rk), d in b.groupby(["N", "ranker"])]
        out["forest_seed_set"] = dict(n_seeds=ci([r["n_seeds"] for r in forest_runs]),
                                      min_seed_mass=ci([r["min_seed_mass"] for r in forest_runs]),
                                      seed_share_eligible=ci([r["seed_share_eligible"] for r in forest_runs]))
    if pg_runs:
        p = pd.DataFrame([dict(seed=r["seed"], **x) for r in pg_runs for x in r["q1"]])
        out["playground_fixed_seed"] = [dict(mode=md, ranker=rk, g=g, m=m, share_top1=float(d.top1.mean()),
                                             share_top20=float(d.top20.mean()),
                                             share_top1_nonseed=float(d.top1_nonseed.mean()),
                                             rank_zero_spend=ci(d.rank_zero_spend), n_elig=ci(d.n_elig))
                                        for (md, rk, g, m), d in p.groupby(["mode", "ranker", "g", "m"])]
    return out


# ---------------- dry run ----------------
def toy_check():
    """Solver sanity on a 6-node toy graph (no real data): EigenTrust sums to 1, PPR is linear in q,
    min_spend_open respects its budget arithmetic."""
    src = np.array([0, 1, 1, 2, 2, 3, 3, 4]); dst = np.array([1, 0, 2, 1, 3, 2, 4, 3])
    W = build_W(6, src, dst, np.ones(len(src)))                  # node 5 isolated (dangling)
    p = np.zeros(6); p[0] = 1
    t = eigentrust(W, p); assert abs(t.sum() - 1) < 1e-6, t.sum()
    q1, q2 = np.eye(6)[0], np.eye(6)[3]
    assert np.allclose(ppr(W, q1 + 2 * q2), ppr(W, q1) + 2 * ppr(W, q2), atol=1e-6)
    st = dict(rH_elig=np.array([1.0, 0.5]), rH_T=0.1, u_t=0.2, u_s=0.1)
    assert min_spend_open(st, 0.5, 3, 100) == 300.0              # 0.2 + 2*0.1 >= 0.4 -> 3 seeds
    assert min_spend_open(st, 0.5, 1, 100) == np.inf
    assert cheapest_bundle(2.0, 10, 10) == 100 and cheapest_bundle(1.0, 10, 10) == 10
    assert cheapest_bundle(3.0, 10, 10) == np.inf
    return True


def plan(a):
    n_struct = len(Q.G_GRID) * len(Q.M_GRID)
    rules = 9 if a.full_grid else 3
    print("q1_baselines.py plan (nothing is loaded or computed on data in --dry-run)")
    print(f"  abm dir: {ABM}  (exists: {os.path.isdir(ABM)})")
    print(f"  calibration: {os.path.join(ABM, 'out', 'calibration.json')} "
          f"(exists: {os.path.exists(os.path.join(ABM, 'out', 'calibration.json'))})")
    print(f"  seeds: {a.seeds}  worlds: {a.worlds}  nproc: {a.nproc}  full_grid: {a.full_grid}")
    print(f"  forest: {rules} Sim builds/seed, {n_struct} attack structures each; personalized on all; "
          f"fixed-seed + open-seed + raw on rule b w=0.5" + (" and every (rule,w)" if a.full_grid else ""))
    print(f"  N_SEEDS={N_SEEDS} TAU_OPEN={TAU_OPEN} EIGEN_A={EIGEN_A} ALPHA={ALPHA} batch N={BATCH_N}")
    print(f"  output: {OUT_FILE}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--nproc", type=int, default=9)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--worlds", default="forest,playground")
    ap.add_argument("--full-grid", action="store_true", help="recompute rule-invariant rankers for every (rule, w)")
    a = ap.parse_args()
    plan(a)
    if a.dry_run:
        print("  toy solver check:", "ok" if toy_check() else "FAILED")
        return
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time(); worlds = a.worlds.split(",")
    jobs = [(sd, a.full_grid) for sd in range(a.seeds)]
    fr = pg = []
    with Pool(a.nproc) as pool:
        if "playground" in worlds:
            pg = pool.map(playground_job, jobs); print("playground", round(time.time() - t0), "s", flush=True)
        if "forest" in worlds:
            fr = pool.map(forest_job, jobs); print("forest", round(time.time() - t0), "s", flush=True)
    res = {"label": "Q1 trusted-seed baselines; forest = simulation seeded by real data, playground = SYNTHETIC",
           "settings": dict(N_SEEDS=N_SEEDS, seed_rule="top N_SEEDS honest persons by attested mass, seeded tie-break",
                            TAU_OPEN=TAU_OPEN, EIGEN_A=EIGEN_A, alpha=ALPHA, G_GRID=Q.G_GRID, M_GRID=Q.M_GRID,
                            C_LOW=Q.C_LOW, C_SOC=Q.C_SOC, W_GRID=Q.W_GRID, spawn=[Q.SPAWN_F, Q.SPAWN_H],
                            seeds=a.seeds, full_grid=a.full_grid,
                            note="spend inf = not reachable by purchase on this grid"),
           "summary": summarize(fr, pg), "runs_forest": fr, "runs_playground": pg,
           "runtime_s": round(time.time() - t0, 1)}
    with open(OUT_FILE, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", OUT_FILE, "in", res["runtime_s"], "s")


if __name__ == "__main__":
    # set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 in the environment (RUN.md),
    # as run_all.py does; setting them here would be too late (numpy is already imported)
    main()
