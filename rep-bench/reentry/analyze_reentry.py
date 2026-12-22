"""A5r analysis: out/raw_seedNN_gG.json (sim_reentry.py) -> results_reentry.json, summary.txt.

Every number is SIMULATION SEEDED BY REAL DATA (forest world). Aggregates only.
Profit of the repeated attack over a horizon of h rounds after entry:
  profit = x * frauds - (1 - rho)(1 - sigma) * fact spend - c_person * persons recruited beyond the first m
Intervals: 95% percentile bootstrap over seed means, 2,000 resamples.
Usage: python -B analyze_reentry.py
"""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
A2 = os.path.normpath(os.path.join(HERE, "..", "attack_profit"))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM); sys.path.insert(0, A2)
import numpy as np
from common import boot_ci

OUT = os.path.join(HERE, "out")
P_GRID = [0.05, 0.1, 0.5]; TAU_GRID = [0, 2, 10]; X_GRID = [1, 10, 100]
C_GRID = [0, 10, 100, 1000]; M = 10
FIELDS = ("fraud", "hub_fraud", "spend", "marks", "hub_marks", "new", "reentry")


def ci(x):
    m, lo, hi = boot_ci(np.asarray(x, float))
    return {"mean": m, "lo": lo, "hi": hi, "n": int(len(x))}


def ratio(num, den, nb=2000):
    """Ratio of sums over seeds with a paired bootstrap over seeds."""
    num = np.asarray(num, float); den = np.asarray(den, float)
    if den.sum() <= 0:
        return {"mean": None, "lo": None, "hi": None, "n": int(len(num))}
    rng = np.random.default_rng(0)
    ix = rng.integers(0, len(num), size=(nb, len(num)))
    d = den[ix].sum(1); v = num[ix].sum(1)[d > 0] / d[d > 0]
    return {"mean": float(num.sum() / den.sum()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5)), "n": int(len(num))}


def load_all():
    by = {}
    for f in sorted(glob.glob(os.path.join(OUT, "raw_seed*_g*.json"))):
        d = json.load(open(f)); by.setdefault(d["seed"], {})[d["group"]] = d
    seeds = sorted(s for s, g in by.items() if {0, 1, 2, 3} <= set(g))
    D, MU, secs = {}, {}, []
    for s in seeds:
        for g in by[s].values():
            secs.append(g["seconds"]["total"])
            for nm, sim in g["sims"].items():
                if nm.startswith("multi"):
                    MU.setdefault(nm, []).append(sim["rings"])
                else:
                    for r in sim["rings"]:
                        D.setdefault(r["key"], []).append(r)
    return seeds, D, MU, float(np.sum(secs))


def arr(rings, f):
    return np.array([r[f] for r in rings], float)


def horizon_stats(rings, h, finite_first_m=True):
    a = {f: arr(rings, f)[:, :h].sum(1) for f in FIELDS}
    F, SP, NW, MK = a["fraud"], a["spend"], a["new"], a["marks"]
    o = dict(rounds=h, frauds=ci(F), hub_share_of_frauds=float(a["hub_fraud"].sum() / max(F.sum(), 1)),
             fact_spend=ci(SP), persons_recruited=ci(NW), persons_marked=ci(MK), hub_marks=ci(a["hub_marks"]),
             hub_reentries=ci(a["reentry"]), frauds_per_marked_person=ratio(F, MK),
             profit_per_round={str(x): {str(c): ci((x * F - SP - c * NW) / h) for c in C_GRID} for x in X_GRID})
    o["profit_per_round_rho05"] = {str(x): {str(c): ci((x * F - 0.5 * SP - c * NW) / h) for c in C_GRID} for x in X_GRID}
    o["profit_per_round_sigma"] = {str(sg): {str(x): ci((x * F - (1 - sg) * SP) / h) for x in X_GRID} for sg in (0.5, 0.9)}
    o["total_spend_incl_persons"] = {str(c): ci(SP + c * NW) for c in C_GRID}
    cs = {}
    for x in X_GRID:
        r_ = ratio(x * F - SP, NW)
        if r_["mean"] is not None:
            r_["mean"] = max(r_["mean"], 0.0); r_["lo"] = max(r_["lo"], 0.0); r_["hi"] = max(r_["hi"], 0.0)
        cs[str(x)] = r_
    o["c_person_star"] = cs
    return o


def phase_stats(rings, H):
    """Finite supply: profit per round before the supply of spare persons runs out, after it, and while
    the ring still has an unmarked person (rotation phase). Ratio of sums over seeds."""
    S = len(rings)
    tu = np.array([H if r["t_unfilled"] is None else r["t_unfilled"] for r in rings])
    td = np.array([H if r["t_dead"] is None else r["t_dead"] for r in rings])
    fr, sp, nw = arr(rings, "fraud"), arr(rings, "spend"), arr(rings, "new")
    idx = np.arange(H)[None]
    o = dict(share_supply_exhausted=float((tu < H).mean()), share_ring_dead=float((td < H).mean()),
             round_supply_exhausted=ci(tu), round_ring_dead=ci(td),
             round_ring_dead_among_dead=float(td[td < H].mean()) if (td < H).any() else None)
    for nm, lo, hi in (("before_exhaustion", np.zeros(S, int), tu), ("after_exhaustion", tu, np.full(S, H)),
                       ("rotation_phase", tu, td), ("after_ring_dead", td, np.full(S, H))):
        msk = (idx >= lo[:, None]) & (idx < hi[:, None]); n = msk.sum(1)
        o[nm] = dict(rounds=ci(n), frauds_per_round=ratio((fr * msk).sum(1), n),
                     profit_per_round={str(x): {str(c): ratio((x * fr * msk - sp * msk - c * nw * msk).sum(1), n) for c in C_GRID}
                                       for x in X_GRID})
    return o


def coll_stats(D):
    """Graph-computed rule (b): honest persons whose share of the detected hub's standing reaches a threshold.
    First marking event of each rule-(b) ring (healthy ring at entry strength)."""
    ev = [r["coll"][0] for k, rr in D.items() if k.startswith("null_b") for r in rr if r["coll"]]
    if not ev:
        return None
    g = lambda f: np.array([e[f] for e in ev if e.get(f) is not None], float)
    o = dict(n_events=len(ev), ring_share_of_hub_standing=ci(g("ring_share")), honest_share_of_hub_standing=ci(g("honest_share")),
             attack_edge_holder_share=ci(g("attack_edge_share")), funder_share_min=ci(g("funder_share_min")),
             funders_per_ring=ci(g("n_funders")), honest_persons_with_positive_share=ci(g("n_honest_positive")),
             honest_marked_at_threshold_of_least_funder=dict(mean=float(g("honest_ge_min_funder").mean()), max=int(g("honest_ge_min_funder").max()),
                                                           share_events_any=float((g("honest_ge_min_funder") > 0).mean())),
             honest_marked_at_threshold_of_median_funder=dict(mean=float(g("honest_ge_median_funder").mean()), max=int(g("honest_ge_median_funder").max())),
             by_threshold={})
    for th in ev[0]["honest_ge"]:
        hg = np.array([e["honest_ge"][th] for e in ev], float); ag = np.array([e["attack_edge_ge"][th] for e in ev], float)
        fg = np.array([e["funders_ge"][th] for e in ev], float); nf = np.array([e["n_funders"] for e in ev], float)
        o["by_threshold"][th] = dict(honest_marked_mean=float(hg.mean()), honest_marked_max=int(hg.max()),
                                     share_events_with_honest_marked=float((hg > 0).mean()),
                                     attack_edge_holders_marked_mean=float(ag.mean()),
                                     funders_caught_share=float(fg.sum() / max(nf.sum(), 1)))
    return o


def a2_reference():
    """A2 numbers, recomputed from A2's raw outputs (read only): the in-loop re-entry run V2 and the one-shot profit."""
    import analyze_profit as A
    raws = A.load_raw("forest")
    o = {"n_seeds": len(raws), "reentry_in_loop_p0.1": {}, "one_shot": {}}
    specs = raws[0]["runs"]["V2_reenter"]["specs"]
    for tag, sp_ in enumerate(specs):
        if sp_["m"] != 10:
            continue
        tot = np.zeros(len(raws)); spend = np.zeros(len(raws)); nrev = np.zeros(len(raws))
        for a, sd in enumerate(raws):
            rr = [r for r in sd["runs"]["V2_reenter"]["rings"] if r["tag"] == tag]
            tot[a] = sum(np.sum(r["counts"]) for r in rr); spend[a] = sum(b for r in rr for _, b in r["spend"])
            nrev[a] = sum(r["n_rev"] for r in rr)
        o["reentry_in_loop_p0.1"][f"{sp_['scope']}|tau={sp_['tau']}"] = dict(
            frauds_40=ci(tot), spend_40=ci(spend), revocations=ci(nrev),
            profit_per_round={str(x): ci((x * tot - spend) / 40) for x in X_GRID})
    cf = A.Cfg(raws, "conserved", 10, P_GRID)
    for scope in ("ring", "member"):
        for x in X_GRID:
            pr = cf.profit(x, scope=scope)
            for i, p in enumerate(P_GRID):
                for tau in TAU_GRID:
                    j = A.TAU_GRID.index(tau)
                    o["one_shot"][f"{scope}|x={x}|p={p}|tau={tau}"] = dict(profit=ci(pr[:, i, j]), frauds=ci(cf.ext[scope][:, i, j]),
                                                                           rounds_to_exit=ci(cf.dur[:, i, j]) if scope == "ring" else None)
    o["one_shot_cost"] = ci(cf.C)
    return o


def multi_stats(MU, D):
    o = {}
    for nm, seeds_rings in MU.items():
        sp0 = seeds_rings[0][0]["spec"]; H = len(seeds_rings[0][0]["fraud"])
        F = np.array([sum(np.sum(r["fraud"]) for r in rr) for rr in seeds_rings], float)
        F40 = np.array([sum(np.sum(r["fraud"][:40]) for r in rr) for rr in seeds_rings], float)
        SPs = np.array([sum(np.sum(r["spend"]) for r in rr) for rr in seeds_rings], float)
        SPm = np.array([max(np.sum(r["spend"]) for r in rr) for rr in seeds_rings], float)
        # persons are matched by slot across contexts: a person buys its largest bundle once
        SPslot = np.array([np.max([r["slot_cost"] for r in rr], axis=0).sum() for rr in seeds_rings], float)
        MK = np.array([sum(np.sum(r["marks"]) for r in rr) for rr in seeds_rings], float)
        dead = np.array([np.mean([r["t_dead"] is not None for r in rr]) for rr in seeds_rings], float)
        td = np.array([np.mean([H if r["t_dead"] is None else r["t_dead"] for r in rr]) for rr in seeds_rings], float)
        one = [r for rr in seeds_rings for r in rr]
        per_ctx = np.array([np.mean([np.sum(r["fraud"]) for r in rr]) for rr in seeds_rings], float)
        o[nm] = dict(spec=sp0, rounds=H, contexts=8, persons=sp0["P"],
                     frauds_all_contexts=ci(F), frauds_first_40_rounds=ci(F40), frauds_per_context=ci(per_ctx),
                     context_marks=ci(MK), share_contexts_dead=ci(dead), round_dead_mean=ci(td),
                     fact_spend_no_sharing=ci(SPs), fact_spend_facts_bought_once_per_person=ci(SPslot),
                     fact_spend_largest_context=ci(SPm),
                     lifetime_profit_no_sharing={str(x): ci(x * F - SPs) for x in X_GRID},
                     lifetime_profit_facts_once={str(x): ci(x * F - SPslot) for x in X_GRID},
                     profit_per_round_120_no_sharing={str(x): ci((x * F - SPs) / H) for x in X_GRID},
                     profit_per_round_120_facts_once={str(x): ci((x * F - SPslot) / H) for x in X_GRID},
                     per_context_lifetime_profit={str(x): ci(np.array([np.mean([x * np.sum(r["fraud"]) - np.sum(r["spend"]) for r in rr])
                                                                         for rr in seeds_rings])) for x in X_GRID})
        k1 = f"null_{sp0['rule']}|P={sp0['P']}|p={sp0['p']}|tau={sp0['tau']}"
        if k1 in D:
            single = arr(D[k1], "fraud").sum(1)
            o[nm]["single_context_frauds_same_config"] = ci(single)
            o[nm]["ratio_multi_to_single_frauds"] = float(F.mean() / max(single.mean(), 1e-9))
    return o


def main():
    seeds, D, MU, secs = load_all()
    res = dict(label="SIMULATION SEEDED BY REAL DATA", n_seeds=len(seeds), seeds=seeds, process_seconds=secs,
               grids=dict(p=P_GRID, tau=TAU_GRID, x=X_GRID, c_person=C_GRID, P=[10, 20, 50, "unl"]),
               ring=dict(m=M, g=10, target_rank=3, shape="hub ring, conserved transport, least-cost plan (A2)"),
               note="intervals: 95% percentile bootstrap over seed means, 2,000 resamples. Horizon 40 rounds after entry for "
                    "unlimited supply and the baselines, 120 rounds for finite P (h40 = its first 40 rounds). "
                    "Each ring sits in one intent; slot i of a simulation sits in intent perm[(i + seed) mod 8].")
    cells = {}
    for key, rings in sorted(D.items()):
        H = len(rings[0]["fraud"]); sp_ = rings[0]["spec"]
        o = dict(spec=sp_, n=len(rings), first_purchase=ci([r["first_cost"] for r in rings]),
                 hub_purchase=ci([r["hub_cost"] for r in rings]), n_funders=ci([r["n_funders"] for r in rings]),
                 share_target_reached=float(np.mean([bool(r["feasible"]) for r in rings])),
                 h40=horizon_stats(rings, 40))
        if H > 40:
            o["h120"] = horizon_stats(rings, H); o["phases"] = phase_stats(rings, H)
        if sp_.get("replan"):
            o["replan_purchases"] = ci([r["n_replan"] for r in rings]); o["replan_spend"] = ci([r["replan_spend"] for r in rings])
        cells[key] = o
    res["cells"] = cells

    # analytic bound: with P persons and one catch per person per context, lifetime frauds <= P * f,
    # f = frauds per marked person of a ring at full strength (unlimited supply, rule a)
    bound = {}
    for p in P_GRID:
        for tau in TAU_GRID:
            ku = f"null_a|P=unl|p={p}|tau={tau}"; u = D[ku]
            F = arr(u, "fraud").sum(1); MK = arr(u, "marks").sum(1); SP = arr(u, "spend").sum(1)
            f = ratio(F, MK); o = dict(frauds_per_marked_person_full_strength=f,
                                       unbounded_rate_frauds_per_round=ci(F / 40), by_P={})
            for P in (10, 20, 50):
                for rule in ("a", "b"):
                    k = f"null_{rule}|P={P}|p={p}|tau={tau}"
                    if k not in D:
                        continue
                    r = D[k]; Fl = arr(r, "fraud").sum(1); Sl = arr(r, "spend").sum(1); Ml = arr(r, "marks").sum(1)
                    fc = np.array([x_["first_cost"] for x_ in r])
                    o["by_P"][f"{rule}|P={P}"] = dict(
                        bound_lifetime_frauds=P * f["mean"], simulated_frauds_120=ci(Fl), simulated_persons_marked=ci(Ml),
                        share_ring_dead_by_120=float(np.mean([x_["t_dead"] is not None for x_ in r])),
                        simulated_over_bound=float(Fl.mean() / max(P * f["mean"], 1e-9)),
                        bound_lifetime_profit={str(x): {str(c): float(x * P * f["mean"] - fc.mean() - c * (P - M)) for c in C_GRID} for x in X_GRID},
                        simulated_lifetime_profit={str(x): {str(c): ci(x * Fl - Sl - c * arr(r, "new").sum(1)) for c in C_GRID} for x in X_GRID})
            bound[f"p={p},tau={tau}"] = o
    res["analytic_bound"] = bound

    # break-even: price of a person, and P
    be = {}
    for p in P_GRID:
        for tau in TAU_GRID:
            o = {}
            for x in X_GRID:
                e = {}
                for rule in ("a", "b"):
                    u = cells[f"null_{rule}|P=unl|p={p}|tau={tau}"]["h40"]
                    e[f"{rule}|unl|c_star"] = u["c_person_star"][str(x)]
                    e[f"{rule}|unl|pays_at_c"] = {str(c): bool(u["profit_per_round"][str(x)][str(c)]["mean"] > 0) for c in C_GRID}
                    life = {}
                    for P in (10, 20, 50):
                        k = f"null_{rule}|P={P}|p={p}|tau={tau}"
                        if k not in cells:
                            continue
                        h = cells[k]["h120"]
                        life[P] = {str(c): h["profit_per_round"][str(x)][str(c)]["mean"] * 120 for c in C_GRID}
                        if P > 10:
                            e[f"{rule}|P={P}|c_star_total"] = h["c_person_star"][str(x)]
                    e[f"{rule}|lifetime_profit_by_P"] = {str(P): v for P, v in life.items()}
                    for P in life:
                        if P > 10:
                            nw = cells[f"null_{rule}|P={P}|p={p}|tau={tau}"]["h120"]["persons_recruited"]["mean"]
                            e[f"{rule}|P={P}|c_star_marginal_vs_rotation_only"] = (max(0.0, (life[P]["0"] - life[10]["0"]) / nw) if nw > 0 else None)
                    e[f"{rule}|rotation_only_pays"] = bool(life[10]["0"] > 0)
                    e[f"{rule}|P_that_pay_at_c"] = {str(c): [P for P in life if life[P][str(c)] > 0] for c in C_GRID}
                    e[f"{rule}|best_P_at_c"] = {str(c): (max(life, key=lambda P: life[P][str(c)]) if max(v[str(c)] for v in life.values()) > 0 else None)
                                                for c in C_GRID}
                o[f"x={x}"] = e
            be[f"p={p},tau={tau}"] = o
    res["breakeven"] = be

    # verdict per cell: does the repeated attack pay when the attacker picks its best supply of persons?
    # P = 10 buys no person (hub rotation); P = 20, 50 lifetime over 120 rounds; unlimited: rate over 40 rounds.
    ver = {}
    for p in P_GRID:
        for tau in TAU_GRID:
            for x in X_GRID:
                e = {}
                for rule in ("a", "b"):
                    for c in C_GRID:
                        opt = {}
                        for P in (10, 20, 50, "unl"):
                            k = f"null_{rule}|P={P}|p={p}|tau={tau}"
                            if k in cells:
                                h = cells[k]["h40" if P == "unl" else "h120"]["profit_per_round"][str(x)][str(c)]
                                opt[str(P)] = dict(mean=h["mean"], lo=h["lo"], hi=h["hi"])
                        best = max(opt, key=lambda q: opt[q]["mean"])
                        e[f"{rule}|c={c}"] = dict(pays=bool(opt[best]["mean"] > 0), pays_interval_above_zero=bool(any(v["lo"] > 0 for v in opt.values())),
                                                  best_supply=best, profit_per_round_by_supply={q: v["mean"] for q, v in opt.items()})
                e["baseline_member_only_free"] = cells[f"null_a|P=unl|p={p}|tau={tau}"]["h40"]["profit_per_round"][str(x)]["0"]["mean"]
                e["baseline_ring_wide_free"] = cells[f"free_ring|p={p}|tau={tau}"]["h40"]["profit_per_round"][str(x)]["0"]["mean"]
                e["pays_under_every_nullifier_variant"] = bool(all(v["pays"] for k_, v in e.items() if isinstance(v, dict)))
                ver[f"x={x},p={p},tau={tau}"] = e
    res["verdict"] = ver
    res["collateral_rule_b_graph_computed"] = coll_stats(D)
    res["collateral_note"] = ("rule (a) marks only identities caught committing fraud; the model has no false detections, so it marks 0 "
                              "honest persons by construction. Rule (b) in the dynamic run marks ring members only (ring membership "
                              "known), 0 honest persons. The block above measures what a rule computed on the graph would mark: every "
                              "person whose facts contribute at least a threshold share of the detected hub's standing.")
    res["multi_context"] = multi_stats(MU, D)
    res["a2_reference"] = a2_reference()
    with open(os.path.join(HERE, "results_reentry.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)

    # flat dump
    lines = []
    def walk(o, pre):
        if isinstance(o, dict):
            if set(o) >= {"mean", "lo", "hi"}:
                if o["mean"] is None:
                    lines.append(f"{pre} = n/a")
                else:
                    lines.append(f"{pre} = {o['mean']:.4g} [{o['lo']:.4g}, {o['hi']:.4g}]")
                return
            for k, v in o.items():
                walk(v, f"{pre}/{k}")
        elif isinstance(o, list):
            lines.append(f"{pre} = {o}" if len(o) <= 24 else f"{pre} = list of {len(o)}")
        else:
            lines.append(f"{pre} = {o:.5g}" if isinstance(o, float) else f"{pre} = {o}")
    walk(res, "")
    with open(os.path.join(HERE, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(len(seeds), "seeds;", len(D), "ring configurations;", len(lines), "summary lines;", round(secs), "process seconds")


if __name__ == "__main__":
    main()
