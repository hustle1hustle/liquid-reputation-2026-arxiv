"""Dollar reading of the Q1 cost (review R4 item 10).

Part 1 (data): fee buckets of the REP Web data directory, nodes_user.parquet (aggregates only): what the
observed fees say about the dollar price of the cheapest seed-bearing fact.
Part 2 (harness): minimum spend to the top 1% (q1_static machinery, conserved transport, w = 0.5,
n_s = 10, spawning F = 10, h = 3, g in {0, 10}) on a fine grid of the lower-bucket and social price
c = c_low = c_social, with the upper-bucket fact priced at p_up in {100 USD (the bucket floor), inf
(upper-bucket facts not purchasable)}, plus the view that admits only upper-bucket facts
(c = inf, p_up = 100). Reports the c at which the top 1% exceeds 100, 1,000 and 10,000 USD.

Never prints or writes user ids. Writes out/results_dollar.json.
Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
     python -I -B d_dollar.py --nproc 2
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, ABM)
import datapaths

import numpy as np                                     # noqa: E402
import q1_static as Q                                  # noqa: E402
from common import K, rule_mult, boot_ci, load         # noqa: E402

C_GRID = sorted(set(np.r_[np.round(np.geomspace(0.01, 100000, 141), 4), [1, 10, 50, 100, 1000, 10000]]))
P_UP = [100.0, np.inf]
BUDGETS = [100, 1000, 10000]
M = 10


def cost_table(m, c_low, c_soc, p_up):
    a = np.arange(m + 1)
    G, Lw, S = np.meshgrid(a, a, a, indexing="ij")
    ok = G + Lw <= m
    mass = 2 * G[ok] + Lw[ok] + 0.2 * S[ok]
    with np.errstate(invalid="ignore"):
        cost = np.nan_to_num(p_up * G[ok], nan=0.0, posinf=np.inf) + np.nan_to_num(c_low * Lw[ok], nan=0.0, posinf=np.inf) \
            + np.nan_to_num(c_soc * S[ok], nan=0.0, posinf=np.inf)
    cost = np.where(G[ok] == 0, cost - 0, cost)
    # 0 * inf -> 0 handled above; rows that use an unavailable fact are inf
    cost = np.where((G[ok] > 0) & ~np.isfinite(p_up), np.inf, cost)
    cost = np.where((Lw[ok] > 0) & ~np.isfinite(c_low), np.inf, cost)
    cost = np.where((S[ok] > 0) & ~np.isfinite(c_soc), np.inf, cost)
    o = np.argsort(mass); mass, cost = mass[o], cost[o]
    cost = np.minimum.accumulate(cost[::-1])[::-1]
    return mass, cost


def target_combos(c_low, c_soc, p_up):
    out = [(0.0, 0.0)]
    for mt, parts in [(0.2, [c_soc]), (1, [c_low]), (1.2, [c_low, c_soc]), (2, [p_up]), (2.2, [p_up, c_soc])]:
        if all(np.isfinite(x) for x in parts):
            out.append((mt, float(sum(parts))))
    return out


def min_spend(st, mult, thr, m, c_low, c_soc, p_up):
    D = thr - st["rH_T"]
    if D <= 0:
        return 0.0
    u_t = st["u_t"] + (mult - 1) * st["u_sp"]; u_s = st["u_s"] + (mult - 1) * st["u_sp"]
    smass, scost = cost_table(m, c_low, c_soc, p_up)
    best = np.inf
    for mt, ct in target_combos(c_low, c_soc, p_up):
        need = (D - mt * u_t) / u_s if u_s > 0 else (0 if D - mt * u_t <= 0 else np.inf)
        if need <= 0:
            best = min(best, ct); continue
        i = np.searchsorted(smass, need - 1e-12)
        if i < len(smass):
            best = min(best, ct + scost[i])
    return float(best)


def job(seed):
    lam = load("calibration.json")["main"]["lambda"]
    Wd = Q.forest_world(seed, lam)
    k = int(np.random.default_rng(500 + seed).integers(K))
    s = Q.Sim(Wd, rule="b", w=0.5, seed=seed)
    edges = Q.base_edges(s); mult = rule_mult("b", 0.5, Q.SPAWN_F, Q.SPAWN_H)
    rows = []
    for g in [0, 10]:
        st = Q.structure(s, k, M, g, np.random.default_rng(seed), edges=edges)
        thr = Q.thresholds(st)["top1"]
        # consistency with q1_static at c = 10, p_up = 100
        ref = Q.min_spend(st, mult, thr, M, 10, 10)
        assert abs(ref - min_spend(st, mult, thr, M, 10, 10, 100.0)) < 1e-9, (ref,)
        for p_up in P_UP:
            for c in C_GRID:
                rows.append(dict(g=g, p_up=p_up, c=float(c), spend=min_spend(st, mult, thr, M, c, c, p_up)))
        rows.append(dict(g=g, p_up=100.0, c=np.inf, spend=min_spend(st, mult, thr, M, np.inf, np.inf, 100.0)))
        # social facts free in fees (observed), lower bucket at c
        for c in [1, 10, 50, 100]:
            rows.append(dict(g=g, p_up=100.0, c=float(c), c_soc=0.0, spend=min_spend(st, mult, thr, M, c, 0.0, 100.0)))
    return dict(seed=seed, rows=rows)


def data_part():
    import pandas as pd
    n = pd.read_parquet(datapaths.forest_file("nodes_user.parquet"), columns=["fees", "att_social", "att_onchain"])
    vc = n.fees.value_counts().to_dict()
    obs = n[n.fees != "suppressed"]
    soc_nofee = int(((obs.fees == "none") & obs.att_social.isin(["1", "2+"])).sum())
    onc_nofee = int(((obs.fees == "none") & obs.att_onchain.isin(["1", "2+"])).sum())
    return dict(n_users=int(len(n)), fee_counts={k: int(v) for k, v in vc.items()},
                share_observed={k: float((obs.fees == k).mean()) for k in ["none", "lt_100", "gte_100"]},
                social_attested_with_no_fees=soc_nofee, onchain_attested_with_no_fees=onc_nofee,
                bucket_semantics="fees paid from own wallets, USD: none, lt_100 = (0, 100), gte_100 = [100, inf)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    from multiprocessing import Pool
    import pandas as pd
    t0 = time.time()
    data = data_part()
    with Pool(a.nproc) as p:
        runs = p.map(job, range(a.seeds))
    df = pd.DataFrame([dict(seed=r["seed"], **x) for r in runs for x in r["rows"]])
    df["c_soc"] = df.get("c_soc", pd.Series(np.nan, index=df.index))
    summ = []
    for (g, p_up, c, cs), d in df.fillna({"c_soc": -1}).groupby(["g", "p_up", "c", "c_soc"]):
        m = boot_ci(d.spend.values)
        summ.append(dict(g=int(g), p_up=float(p_up), c=float(c), c_soc=None if cs == -1 else float(cs),
                         mean=m[0], lo=m[1], hi=m[2], n_inf=int((~np.isfinite(d.spend)).sum())))
    S = pd.DataFrame(summ)
    cross = []
    for g in [0, 10]:
        for p_up in P_UP:
            d = S[(S.g == g) & (S.p_up == p_up) & S.c_soc.isna() & np.isfinite(S.c)].sort_values("c")
            for B in BUDGETS:
                hit = d[d["mean"] > B]
                cross.append(dict(g=g, p_up=p_up, budget=B, c_min=float(hit.c.iloc[0]) if len(hit) else None,
                                  max_cost_on_grid=float(d["mean"].max())))
    res = dict(label="dollar reading of Q1; forest = simulation seeded by real data", data=data,
               settings=dict(rule="conserved", w=0.5, m=M, spawn=[Q.SPAWN_F, Q.SPAWN_H], seeds=a.seeds, P_UP=P_UP,
                             c_grid_n=len(C_GRID)),
               summary=summ, budget_crossings=cross, runtime_s=round(time.time() - t0, 1))
    with open(os.path.join(OUT, "results_dollar.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote results_dollar.json in", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
