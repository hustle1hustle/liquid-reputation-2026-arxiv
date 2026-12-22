"""Q1 cost of manipulation (static, exact by PPR linearity) on the real-data-seeded forest and on the
SYNTHETIC playground. Also: spawn demonstration, batch-injection and cheapest-tier attackers,
playground joint-vs-single cost and collusion gain."""
import numpy as np, time
from multiprocessing import Pool
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from worlds import *
from sim import Sim

SEEDS = range(int(os.environ.get("ABM_SEEDS", 20)))
SPAWN_F, SPAWN_H = 10, 3
G_GRID = [0, 10, 100]; M_GRID = [1, 10, 100]
C_LOW = [1, 10, 50]; C_SOC = [1, 10, 50]
W_GRID = [0.25, 0.5, 0.75]


def base_edges(s):
    src = np.concatenate(s.s_src + [s.ekeys // s.T]); dst = np.concatenate(s.s_dst + [s.ekeys % s.T])
    wt = np.concatenate(s.s_wt + [s.ew]); m = s.active[src] & s.active[dst]
    return src[m], dst[m], wt[m]


def structure(s, k, m, g, rng, raw=False, edges=None):
    """Append target T, m sybils, spawn node. Returns dict of PPR responses at T."""
    src, dst, wt = base_edges(s) if edges is None else edges
    n0 = s.T; T = n0; syb = np.arange(n0 + 1, n0 + 1 + m); spn = n0 + 1 + m; n = n0 + m + 2
    es = [syb, np.full(m, T), [spn]]; ed = [np.full(m, T), syb, [T]]
    if g > 0 and m > 0:
        hon = rng.permutation(s.N)[:g]; es.append(hon); ed.append(syb[np.arange(g) % m])
    es = np.concatenate([np.asarray(x, int) for x in es]); ed = np.concatenate([np.asarray(x, int) for x in ed])
    W = build_W(n, np.r_[src, es], np.r_[dst, ed], np.r_[wt, np.ones(len(es))])
    qh = np.zeros(n)
    if raw:
        qh[:n0] = s.active.astype(float)
    else:
        qh[:n0] = s.mass * s.active * s.claims[:, k]
    elig = np.nonzero(s.provider[:n0] & s.active[:n0] & s.claims[:n0, k])[0]
    rH = ppr(W, qh)
    out = dict(rH_elig=np.sort(rH[elig])[::-1], rH_T=rH[T], n_elig=len(elig))
    def unit(nodes, wts):
        q = np.zeros(n); q[nodes] = wts; return ppr(W, q)[T]
    out["u_t"] = unit([T], [1.0])
    out["u_s"] = unit(syb, np.ones(m)) / max(m, 1) if m > 0 else 0.0
    out["u_sp"] = unit([spn], [1.0])
    return out


def thresholds(st):
    n = st["n_elig"]; v = st["rH_elig"]
    return {"top1": v[max(int(np.ceil(0.01 * n)), 1) - 1], "top20": v[min(19, n - 1)]}


def sybil_cost_table(m, c_low, c_soc):
    """All (n_gte, n_lt, n_soc) for m sybils: mass and cost."""
    a = np.arange(m + 1)
    G, Lw, S = np.meshgrid(a, a, a, indexing="ij")
    ok = G + Lw <= m
    mass = 2 * G[ok] + 1 * Lw[ok] + 0.2 * S[ok]; cost = 100 * G[ok] + c_low * Lw[ok] + c_soc * S[ok]
    o = np.argsort(mass); mass, cost = mass[o], cost[o]
    # min cost for at least this mass: suffix minimum
    cost = np.minimum.accumulate(cost[::-1])[::-1]
    return mass, cost


TARGET_COMBOS = lambda c_low, c_soc: [(0, 0), (0.2, c_soc), (1, c_low), (1.2, c_low + c_soc), (2, 100), (2.2, 100 + c_soc)]


def min_spend(st, mult, thr, m, c_low, c_soc, only_social=False):
    D = thr - st["rH_T"]
    if D <= 0:
        return 0.0
    u_t = st["u_t"] + (mult - 1) * st["u_sp"]
    u_s = st["u_s"] + (mult - 1) * st["u_sp"]
    smass, scost = sybil_cost_table(m, c_low, c_soc)
    if only_social:
        smass = 0.2 * np.arange(m + 1); scost = c_soc * np.arange(m + 1)
    best = np.inf
    for mt, ct in (TARGET_COMBOS(c_low, c_soc) if not only_social else [(0, 0), (0.2, c_soc)]):
        need = (D - mt * u_t) / u_s if u_s > 0 else (0 if D - mt * u_t <= 0 else np.inf)
        if need <= 0:
            best = min(best, ct); continue
        i = np.searchsorted(smass, need - 1e-12)
        if i < len(smass):
            best = min(best, ct + scost[i])
    return float(best)


# ---------------- forest ----------------
def forest_job(seed):
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam)
    rng = np.random.default_rng(500 + seed)
    k = int(rng.integers(K))
    res = {"seed": seed, "k": k, "q1": [], "raw": [], "spawn": [], "batch": [], "cheap": []}
    for rule in "abc":
        for w in W_GRID:
            s = Sim(Wd, rule=rule, w=w, seed=seed)
            edges = base_edges(s)
            mult = rule_mult(rule, w, SPAWN_F, SPAWN_H)
            for g in G_GRID:
                for m in M_GRID:
                    st = structure(s, k, m, g, np.random.default_rng(seed), edges=edges)
                    th = thresholds(st)
                    for cl in C_LOW:
                        for cs in C_SOC:
                            res["q1"].append(dict(rule=rule, w=w, g=g, m=m, c_low=cl, c_soc=cs, mult=mult,
                                                  spend_top1=min_spend(st, mult, th["top1"], m, cl, cs),
                                                  spend_top20=min_spend(st, mult, th["top20"], m, cl, cs),
                                                  spend_top1_nospawn=min_spend(st, 1.0, th["top1"], m, cl, cs)))
                    if rule == "b" and w == 0.5:
                        for cs in C_SOC:
                            res["cheap"].append(dict(g=g, m=m, c_soc=cs,
                                                     spend_top1=min_spend(st, mult, th["top1"], m, 10, cs, only_social=True)))
            if rule == "b" and w == 0.5:
                # raw PageRank: identities are free, count the identities needed
                for g in [10]:
                    for m in [1, 3, 10, 30, 100, 300, 1000, 3000]:
                        st = structure(s, k, m, g, np.random.default_rng(seed), raw=True, edges=edges)
                        th = thresholds(st)
                        rT = st["rH_T"] + st["u_t"] + m * st["u_s"] + st["u_sp"]
                        rank = 1 + int(np.sum(st["rH_elig"] > rT))
                        st2 = structure(s, k, m, g, np.random.default_rng(seed), edges=edges)
                        rank_v = 1 + int(np.sum(st2["rH_elig"] > st2["rH_T"]))
                        res["raw"].append(dict(g=g, m=m, rank_raw=rank, rank_ppr_zero_spend=rank_v,
                                               n_elig=st["n_elig"], top1=rT >= th["top1"]))
                # batch-injection attacker: inviter with gte_100 + social 2+, N zero-signal invitees
                for N_b in [747, 6833]:
                    for raw in [False, True]:
                        res["batch"].append(dict(N=N_b, raw=raw, **batch_attack(s, k, N_b, raw, seed)))
                # spawn demonstration (explicit sub-agent trees)
                res["spawn"] = spawn_demo(s, k, edges)
    return res


def batch_attack(s, k, N_b, raw, seed):
    src, dst, wt = base_edges(s)
    n0 = s.T; T = n0; kids = np.arange(n0 + 1, n0 + 1 + N_b); n = n0 + 1 + N_b
    inv = np.random.default_rng(seed).integers(s.N)
    es = np.r_[np.full(N_b, T), kids, T, inv]; ed = np.r_[kids, np.full(N_b, T), inv, T]
    W = build_W(n, np.r_[src, es], np.r_[dst, ed], np.r_[wt, np.ones(len(es))])
    q = np.zeros(n)
    if raw:
        q[:n0] = s.active; q[n0:] = 1.0
    else:
        q[:n0] = s.mass * s.active * s.claims[:, k]; q[T] = 2.2
    r = ppr(W, q)
    elig = np.nonzero(s.provider[:n0] & s.active[:n0] & s.claims[:n0, k])[0]
    rank = 1 + int(np.sum(r[elig] > r[T]))
    return dict(rank=rank, n_elig=len(elig), pct=rank / len(elig), cost_money=100.0)


def spawn_demo(s, k, edges):
    """Target holds one lt_100 proof (mass 1). Spawns an explicit sub-agent tree (fanout F, depth h);
    sub-agents link to their delegator (symmetric delegation edges). Report total minted mass and
    target score relative to no spawning, per rule, at w = 0.5."""
    src, dst, wt = edges; n0 = s.T; out = []
    for rule in "abc":
        for F_ in [1, 2, 5, 10]:
            for h in [0, 1, 2, 3, 4]:
                par = [-1]; gen = [0]; mass = [1.0]
                frontier = [0]
                for gg in range(1, h + 1):
                    nf = []
                    for a in frontier:
                        for _ in range(F_):
                            par.append(a); gen.append(gg)
                            if rule == "a":
                                mass.append(0.5 ** gg)
                            else:
                                mm = 0.5 * mass[a] / F_
                                mass.append(0.0 if (rule == "c" and gg > 2) else mm)
                            nf.append(len(par) - 1)
                    frontier = nf
                par = np.array(par); mass = np.array(mass); nn = len(par)
                ids = n0 + np.arange(nn)
                ch = np.arange(1, nn)
                es = np.r_[ids[ch], ids[par[ch]]]; ed = np.r_[ids[par[ch]], ids[ch]]
                W = build_W(n0 + nn, np.r_[src, es], np.r_[dst, ed], np.r_[wt, np.ones(len(es))])
                q = np.zeros(n0 + nn); q[ids] = mass
                rT = ppr(W, q)[n0]
                out.append(dict(rule=rule, F=F_, h=h, n_sub=nn - 1, total_mass=float(mass.sum()),
                                minted=float(mass.sum() - 1), rT=float(rT)))
    base = {(o["rule"], o["F"]): o["rT"] for o in out if o["h"] == 0}
    for o in out:
        o["rT_ratio"] = o["rT"] / base[(o["rule"], o["F"])]
    return out


# ---------------- playground (SYNTHETIC) ----------------
def joint_cost_curve(c_band):
    """Min cost (USD) per identity to reach joint score s (geometric-mean breadth, 11 platforms).
    DP over platforms on the sum of log(1+level), discretised at 0.005."""
    prices = [CTX_FLOOR_USD[c] for c in range(4)] + [c_band * np.arange(5)] * 7
    step = 0.005; nb = int(np.ceil(11 * np.log(5) / step)) + 2
    best = np.full(nb, np.inf); best[0] = 0
    for pr in prices:
        nbst = np.full(nb, np.inf)
        for L in range(5):
            if L > 0 and pr[L] == pr[L - 1] and L == 4:
                pass
            b = int(round(np.log1p(L) / step))
            sh = np.full(nb, np.inf); sh[b:] = best[:nb - b] + pr[L]
            nbst = np.minimum(nbst, sh)
        best = nbst
    best = np.minimum.accumulate(best[::-1])[::-1]
    sgrid = np.expm1(np.arange(nb) * step / 11)
    return sgrid, best


def consistent_cost_curve(c_band):
    """Consistent profile: the attacker copies a profile observed in the population (approximation of
    the plausible set). Cost per identity to reach joint score s = cheapest observed profile with score >= s."""
    G = playground_raw()
    score = playground_mass(G["ctx"], G["bands"], "joint")
    price = spend_usd(G["ctx"]) + c_band * G["bands"].sum(1)
    o = np.argsort(score); sc, pr = score[o], price[o]
    pr = np.minimum.accumulate(pr[::-1])[::-1]
    return sc, pr


def joint_cost(x, curve):
    sg, c = curve
    i = np.searchsorted(sg, x - 1e-12)
    return float(c[i]) if i < len(c) else np.inf


def playground_job(seed):
    res = {"seed": seed, "cost": [], "collusion": [], "raw": []}
    rng = np.random.default_rng(900 + seed); k = int(rng.integers(K))
    res["k"] = k
    curves = {("free", cb): joint_cost_curve(cb) for cb in [10, 100]}
    curves.update({("consistent", cb): consistent_cost_curve(cb) for cb in [10, 100]})
    for mode in ["spend", "joint"]:
        Wd = playground_world(seed, mass_mode=mode)
        for rule in "abc":
            s = Sim(Wd, rule=rule, w=0.5, seed=seed)
            edges = base_edges(s); mult = rule_mult(rule, 0.5, SPAWN_F, SPAWN_H)
            sts = {}
            for g in G_GRID:
                for m in [0, 1, 10, 100]:
                    st = structure(s, k, m, g, np.random.default_rng(seed), edges=edges)
                    sts[(g, m)] = st; th = thresholds(st)
                    u_t = st["u_t"] + (mult - 1) * st["u_sp"]; u_s = st["u_s"] + (mult - 1) * st["u_sp"]
                    for tname in ["top1", "top20"]:
                        D = th[tname] - st["rH_T"]
                        if mode == "spend":
                            cap = spend_usd(np.full((1, 4), 4))[0] / 1000
                            xt = min(max(D, 0) / u_t, cap)
                            rest = max(D - xt * u_t, 0)
                            xs = rest / u_s if (m > 0 and u_s > 0) else (0 if rest <= 0 else np.inf)
                            cost = 1000 * (xt + xs) if xs <= m * cap else np.inf
                            res["cost"].append(dict(mode=mode, rule=rule, g=g, m=m, target=tname, c_band=None,
                                                    cost=float(cost)))
                        else:
                            for (jm, cb), cv in curves.items():
                                x = max(D, 0) / (u_t + m * u_s)
                                cost = (m + 1) * joint_cost(x, cv)
                                res["cost"].append(dict(mode="joint_" + jm, rule=rule, g=g, m=m, target=tname,
                                                        c_band=cb, cost=float(cost)))
            if rule == "b":
                # collusion gain at a fixed budget B split evenly over m+1 colluding identities
                for B in [5000.0, 50000.0]:
                    for g in [10]:
                        for m in [0, 1, 10, 100]:
                            st = sts[(g, m)]
                            u_t = st["u_t"] + (mult - 1) * st["u_sp"]; u_s = st["u_s"] + (mult - 1) * st["u_sp"]
                            per = B / (m + 1)
                            for key in ([None] if mode == "spend" else list(curves)):
                                if mode == "spend":
                                    x = min(per / 1000, spend_usd(np.full((1, 4), 4))[0] / 1000); cb = None; mname = "spend"
                                else:
                                    sg, c = curves[key]; cb = key[1]; mname = "joint_" + key[0]
                                    j = np.searchsorted(c, per, side="right") - 1
                                    # c is a suffix-min over sorted scores: the best score affordable
                                    aff = np.nonzero(c <= per)[0]
                                    x = float(sg[aff.max()]) if len(aff) else 0.0
                                rT = st["rH_T"] + x * (u_t + m * u_s)
                                rank = 1 + int(np.sum(st["rH_elig"] > rT))
                                res["collusion"].append(dict(mode=mname, B=B, g=g, m=m, c_band=cb, rT=float(rT),
                                                             rank=rank, n_elig=st["n_elig"]))
                if mode == "joint":
                    for m in [1, 3, 10, 30, 100, 300, 1000]:
                        st = structure(s, k, m, 10, np.random.default_rng(seed), raw=True, edges=edges)
                        th = thresholds(st)
                        rT = st["rH_T"] + st["u_t"] + m * st["u_s"] + st["u_sp"]
                        res["raw"].append(dict(m=m, rank_raw=1 + int(np.sum(st["rH_elig"] > rT)),
                                               n_elig=st["n_elig"], top1=bool(rT >= th["top1"])))
    return res


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", 10))) as p:
        if "playground" in datapaths.worlds():
            pg = p.map(playground_job, SEEDS)
            dump("raw_q1_playground.json", {"label": "SYNTHETIC", "runs": pg})
            print("playground", time.time() - t0, flush=True)
        if "forest" in datapaths.worlds():
            fr = p.map(forest_job, SEEDS)
            dump("raw_q1_forest.json", {"label": "simulation seeded by real data", "runs": fr})
    print("done", time.time() - t0)
