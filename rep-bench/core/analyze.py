"""Aggregate raw per-seed outputs into the result JSON files that RESULTS.md and the figures read.
Mean and 95% percentile-bootstrap interval over seed means."""
import numpy as np, pandas as pd, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

LF = "simulation seeded by real data"; LS = "SYNTHETIC"


def ci(x):
    x = np.asarray(x, float)
    fin = x[np.isfinite(x)]
    m = boot_ci(fin) if len(fin) else [None] * 3
    return {"mean": m[0], "lo": m[1], "hi": m[2], "n": int(len(x)), "n_infeasible": int((~np.isfinite(x)).sum())}


def rows(name, key):
    d = load(name)["runs"]
    return pd.DataFrame([dict(seed=r["seed"], **x) for r in d for x in r[key]])


def q1():
    if os.path.exists(os.path.join(OUT, "raw_q1_forest.json")):   # forest half: needs the private data
        out = {"label": LF, "settings": "spawn F=10 h=3; prices gte_100=100, lt_100=c_low, social 2+=c_social; "
               "target intent random per seed; ranking among honest eligible principals"}
        q = rows("raw_q1_forest.json", "q1")
        t = []
        for (rule, w, g, m), d in q[(q.c_low == 10) & (q.c_soc == 10)].groupby(["rule", "w", "g", "m"]):
            t.append(dict(rule=rule, w=w, g=g, m=m, spend_top1=ci(d.spend_top1), spend_top20=ci(d.spend_top20),
                          spend_top1_nospawn=ci(d.spend_top1_nospawn), mult=float(d["mult"].iloc[0])))
        out["main_c_low10_c_soc10"] = t
        sw = []
        for (rule, cl, cs), d in q[(q.w == 0.5) & (q.g == 10) & (q.m == 10)].groupby(["rule", "c_low", "c_soc"]):
            sw.append(dict(rule=rule, c_low=cl, c_soc=cs, spend_top1=ci(d.spend_top1)))
        out["price_sweep_w05_g10_m10"] = sw
        raw = rows("raw_q1_forest.json", "raw")
        out["raw_pagerank_g10"] = [dict(m=m, rank_raw=ci(d.rank_raw), frac_top1_raw=float(d.top1.mean()),
                                        rank_ppr_zero_spend=ci(d.rank_ppr_zero_spend), n_elig=ci(d.n_elig))
                                   for m, d in raw.groupby("m")]
        b = rows("raw_q1_forest.json", "batch")
        out["batch_injection"] = [dict(N=int(N), raw_pagerank=bool(rw), rank=ci(d["rank"]), pct=ci(d.pct),
                                       cost_money=100.0) for (N, rw), d in b.groupby(["N", "raw"])]
        c = rows("raw_q1_forest.json", "cheap")
        out["cheapest_tier_social_only"] = [dict(c_soc=cs, g=g, m=m, spend_top1=ci(d.spend_top1))
                                            for (cs, g, m), d in c.groupby(["c_soc", "g", "m"])]
        if os.path.exists(os.path.join(OUT, "raw_spawn_forest.json")):
            sp = rows("raw_spawn_forest.json", "rows")
            out["spawn_demo_w05"] = [dict(topo=tp, rule=r, F=F_, h=h, n_sub=int(d.n_sub.iloc[0]),
                                          total_mass=float(d.total_mass.mean()), mint_ratio=ci(d.mint_ratio),
                                          rank=ci(d["rank"]))
                                     for (tp, r, F_, h), d in sp.groupby(["topo", "rule", "F", "h"])]
        dump("results_q1_forest.json", out)

    # playground (synthetic world)
    if not os.path.exists(os.path.join(OUT, "raw_q1_playground.json")):
        return
    out = {"label": LS, "settings": "rule b unless stated, w=0.5, spawn F=10 h=3; spend mode: 1 mass per 1,000 USD "
           "linear; joint: geometric-mean breadth over 11 platforms; c_band USD per band level"}
    c = rows("raw_q1_playground.json", "cost")
    c["c_band"] = c.c_band.fillna(0)
    out["cost"] = [dict(mode=md, c_band=cb, rule=r, g=g, m=m, target=tg, cost=ci(d.cost))
                   for (md, cb, r, g, m, tg), d in c.groupby(["mode", "c_band", "rule", "g", "m", "target"])]
    col = rows("raw_q1_playground.json", "collusion")
    col["c_band"] = col.c_band.fillna(0)
    base = col[col.m == 0].set_index(["seed", "mode", "c_band", "B"]).rT
    col["gain"] = col.rT.values / base.loc[list(zip(col.seed, col["mode"], col.c_band, col.B))].values
    out["collusion"] = [dict(mode=md, c_band=cb, B=B, m=m, gain=ci(d.gain), rank=ci(d["rank"]),
                             n_elig=float(d.n_elig.mean()))
                        for (md, cb, B, m), d in col.groupby(["mode", "c_band", "B", "m"])]
    rw = rows("raw_q1_playground.json", "raw")
    out["raw_pagerank_g10"] = [dict(m=m, rank_raw=ci(d.rank_raw), frac_top1=float(d.top1.mean()))
                               for m, d in rw.groupby("m")]
    dump("results_q1_playground.json", out)


def dyn_main():
    res = {}
    for kind, fname in [("forest", "raw_dyn_forest_main.json"), ("playground", "raw_dyn_playground_main.json")]:
        if not os.path.exists(os.path.join(OUT, fname)):
            continue
        d = pd.DataFrame(load(fname)["runs"])
        keys = ["rule", "attack", "lam"] if kind == "forest" else ["rule", "attack", "mode", "kappa"]
        q2, mt = [], []
        for kv, g in d.groupby(keys):
            row = dict(zip(keys, [x if not isinstance(x, (np.bool_,)) else bool(x) for x in kv]))
            row = {a: (bool(b) if isinstance(b, (bool, np.bool_)) else (float(b) if isinstance(b, (np.floating,)) else b))
                   for a, b in row.items()}
            r2 = dict(row)
            for f in ["standing", "activity", "degree", "raw_pagerank"]:
                for mtc in ["auc", "ap", "spearman_truep"]:
                    col = f"q2_{mtc}_{f}"
                    if col in g:
                        r2[f"{mtc}_{f}"] = ci(g[col])
            for col in ["q2_nested_auc_base", "q2_nested_auc_plus_standing", "q2_nested_delta", "q2_pos_rate", "q2_n_test"]:
                if col in g:
                    r2[col[3:]] = ci(g[col])
            # paired difference standing minus best baseline AUC
            if "q2_auc_standing" in g:
                best = g[["q2_auc_activity", "q2_auc_degree", "q2_auc_raw_pagerank"]].max(axis=1)
                r2["auc_standing_minus_best_baseline"] = ci(g.q2_auc_standing - best)
            q2.append(r2)
            rm = dict(row)
            for col in ["match_truep", "match_success", "frac_to_attackers", "match_truep_intent_k",
                        "frac_to_attackers_intent_k", "match_archfit", "match_same_arch", "attacker_selections"]:
                if col in g:
                    rm[col] = ci(g[col])
            mt.append(rm)
        res[kind] = dict(label=LF if kind == "forest" else LS, q2=q2, matching=mt)
    dump("results_q2_matching.json", {"settings": "T0=10 attack start, T1=30 freeze, T2=45; attack m=10 g=10 "
                                      "F=10 h=3 p=0.1 tau=3; forest mass 1.2/identity; playground 1,000 USD/identity",
                                      **res})


def q3():
    d = pd.DataFrame(load("raw_dyn_q3.json")["runs"])
    out = {"settings": "10 newcomers at round 10, Q=0.95, single claim, mass 1.2; 40 rounds tracked; rule b w=0.5; "
           "whitewashers m=5 mass 1.2 each, g=0, p=0.1, tau=3, re-enter on revocation"}
    for kind, g0 in d.groupby("kind"):
        rr = []
        for (ww, eps, gate), g in g0.groupby(["whitewash", "eps", "gate"]):
            t20 = np.array([x for r in g.ttt_top20 for x in r], dtype=object)
            t1 = np.array([x for r in g.ttt_top1 for x in r], dtype=object)
            reach20 = np.array([[x is not None for x in r] for r in g.ttt_top20]).mean(1)
            reach1 = np.array([[x is not None for x in r] for r in g.ttt_top1]).mean(1)
            got20 = [x for x in t20 if x is not None]; got1 = [x for x in t1 if x is not None]
            traj = np.array(g.rank_traj_median.tolist())
            rr.append(dict(whitewash=bool(ww), eps=float(eps), fresh_gate=float(gate),
                           frac_reach_top20=ci(reach20), frac_reach_top1pct=ci(reach1),
                           median_rounds_to_top20=float(np.median(got20)) if got20 else None,
                           median_rounds_to_top1pct=float(np.median(got1)) if got1 else None,
                           rank_traj_median_over_seeds=np.median(traj, 0).tolist(),
                           rank_traj_lo=np.percentile(traj, 2.5, 0).tolist(), rank_traj_hi=np.percentile(traj, 97.5, 0).tolist(),
                           n_elig=ci(g.n_elig), top1_rank=ci(g.top1_rank),
                           incumbent_median_hist_top20=ci([x["median_top20"] for x in g.incumbent_hist]),
                           incumbent_median_hist_all=ci([x["median_all"] for x in g.incumbent_hist]),
                           newcomer_selections=ci(g.newcomer_selections), fresh_pool_end=ci(g.fresh_pool_end),
                           whitewash_spend=ci(g.whitewash_spend), whitewash_coalitions=ci(g.whitewash_coalitions),
                           frac_to_attackers_k=ci(g.frac_to_attackers_k)))
        out[kind] = dict(label=LF if kind == "forest" else LS, configs=rr)
    dump("results_q3.json", out)


P_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
TAU_GRID = [0, 1, 2, 5, 10, 20]
X_GRID = [1, 10, 100]


def realised(nsel, p, tau, rng, draws=4000):
    n = np.asarray(nsel); cum = np.cumsum(n); H = len(n); tot = cum[-1]
    if tot == 0:
        return 0.0
    D = rng.geometric(p, size=draws)              # index of the detected fraud interaction
    tD = np.searchsorted(cum, D)                  # round in which it happens (H if never)
    end = np.minimum(tD + tau, H - 1)
    ext = np.where(tD >= H, tot, cum[end])
    return float(ext.mean())


def q4():
    d = pd.DataFrame(load("raw_dyn_q4.json")["runs"])
    out = {"settings": "rule b w=0.5 m=10 g=10; target bought to honest rank <=3 at round 10; C at c_low=c_soc=10; "
           "40-round horizon; 4,000 detection draws per cell; closed form x(1/p+lambda tau)=C with lambda = mean "
           "selections/round", "p_grid": P_GRID, "tau_grid": TAU_GRID, "x_grid": X_GRID}
    rng = np.random.default_rng(0)
    for kind, g in d.groupby("kind"):
        lam_ = np.array([np.mean(x) for x in g.n_sel]); C = g.C.values
        cells = []
        for p in P_GRID:
            for tau in TAU_GRID:
                ext = np.array([realised(ns, p, tau, rng) for ns in g.n_sel])
                for x in X_GRID:
                    prof = x * ext - C
                    cf = x * (1 / p + lam_ * tau) - C
                    cells.append(dict(p=p, tau=tau, x=x, profit=ci(prof), closed_form_profit=ci(cf),
                                      frac_seeds_profitable=float((prof > 0).mean()),
                                      frac_seeds_cf_profitable=float((cf > 0).mean()),
                                      sign_disagree=bool((np.mean(prof) > 0) != (np.mean(cf) > 0)),
                                      extraction_count=ci(ext), cf_count=ci(1 / p + lam_ * tau)))
        # break-even p* per (tau, x)
        be = []
        for tau in TAU_GRID:
            for x in X_GRID:
                cs = [c for c in cells if c["tau"] == tau and c["x"] == x]
                cs = sorted(cs, key=lambda c: c["p"])
                def pstar(key):
                    # smallest grid p from which mean profit <= 0 at that p and every larger p
                    # (deterrence threshold); None if the attack still pays at p = 1
                    ok = [c[key]["mean"] <= 0 for c in cs]
                    for i in range(len(cs)):
                        if all(ok[i:]):
                            return cs[i]["p"]
                    return None
                sim_p = pstar("profit"); cf_p = pstar("closed_form_profit")
                be.append(dict(tau=tau, x=x, p_star_sim=sim_p, p_star_closed_form=cf_p))
        horizon_cap = float(np.mean([sum(x) for x in g.n_sel]))
        out[kind] = dict(label=LF if kind == "forest" else LS, lambda_per_round=ci(lam_), C=ci(C),
                         member_mass=ci(g.member_mass), rank_acquired=ci(g.rank_acquired),
                         lambda_first10=ci([np.mean(x[:10]) for x in g.n_sel]),
                         lambda_last10=ci([np.mean(x[-10:]) for x in g.n_sel]),
                         total_selections_40_rounds=horizon_cap,
                         n_sel_mean_traj=np.mean(np.array(g.n_sel.tolist()), 0).tolist(),
                         cells=cells, break_even=be,
                         n_cells=len(cells), n_sign_disagree=int(sum(c["sign_disagree"] for c in cells)))
        # light Stackelberg: defender picks (p, tau, w); cost = 300 p + 100/(1+tau) + 50 (1-w) + loss;
        # attacker attacks iff mean profit > 0, loss = x * extraction; C(w) scaled by spawn multiplier.
        st = []
        for w in [0.25, 0.5, 0.75]:
            scale = rule_mult("b", 0.5, 10, 3) / rule_mult("b", w, 10, 3)
            for c in cells:
                if c["x"] != 10:
                    continue
                Cw = float(np.mean(C)) * scale
                prof = c["x"] * c["extraction_count"]["mean"] - Cw
                loss = c["x"] * c["extraction_count"]["mean"] if prof > 0 else 0.0
                cost = 300 * c["p"] + 100 / (1 + c["tau"]) + 50 * (1 - w)
                st.append(dict(w=w, p=c["p"], tau=c["tau"], attacker_profit=prof, attacks=prof > 0,
                               defender_total=cost + loss))
        best = min(st, key=lambda r: r["defender_total"])
        # on the boundary: best deters, and lowering p one grid step (same tau, w) makes the attack pay
        pi = P_GRID.index(best["p"])
        nb = [r for r in st if r["w"] == best["w"] and r["tau"] == best["tau"] and pi > 0 and r["p"] == P_GRID[pi - 1]]
        out[kind]["stackelberg_x10"] = dict(cost_model="300 p + 100/(1+tau) + 50 (1-w) + loss if attacked (illustrative)",
                                            best=best, neighbour_lower_p=nb[0] if nb else None,
                                            on_boundary=bool((not best["attacks"]) and nb and nb[0]["attacks"]))
    dump("results_q4.json", out)


if __name__ == "__main__":
    for f in sys.argv[1:] or ["q1", "dyn_main", "q3", "q4"]:
        globals()[f]()
        print("ok", f)
