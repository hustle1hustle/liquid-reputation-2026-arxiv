"""A8 task 1: attack profit on the axis r = x / c (extraction per fraud over the price of one fact).

No new simulation for the A2 mechanisms: reads attack_profit/out/raw_forest_seed*.json (per-seed
selection trajectories and acquisition plans) through A2's own Cfg class. The Beta reputation row is
read from out/raw_milk_seed*.json (run 'beta_a2', written by sim_milk.py, A2's review protocol).
All numbers: SIMULATION SEEDED BY REAL DATA (forest world), 20 seeds.

Normalised profit:  Pi / c = r E[N_fraud] - C/c - (c_w/c) E[N_wash] - (S/c) E[N_forfeit].
r*(p, tau) = least r at which the mean profit is zero = mean(cost / c) / mean(E[N_fraud]) (ratio of seed means).
Pi / (x E[N_fraud]) = 1 - r*/r and Pi / spend = r/r* - 1 (both as ratios of seed means).
Intervals: 95% percentile bootstrap over seeds (2,000 resamples).

Writes results_xc.json. Usage: python analyze_xc.py
"""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
A2 = os.path.normpath(os.path.join(HERE, "..", "attack_profit"))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM); sys.path.insert(0, A2)
import numpy as np
import analyze_profit as ap
from analyze_profit import Cfg, pstar, P_GRID, TAU_GRID, P_FINE, SIZES

C_UNIT = 10.0                               # price of one fact in A2 (c_low = c_social = 10)
R_GRID = np.logspace(-2, 2, 81)
R_REF = [0.1, 1.0, 10.0]
REF = [(0.1, 0), (0.1, 2), (0.1, 10)]
NB = 2000
# key, config label, kwargs in A2 price units, normalised parameter text
MECH = [("conserved", "conserved", {}, ""), ("conserved_clique", "conserved_clique", {}, ""), ("raw", "raw", {}, ""),
        ("tr_fixed", "tr_fixed", {}, ""), ("tr_open1", "tr_open1", {}, ""), ("tr_open2", "tr_open2", {}, ""),
        ("eigentrust", "eigentrust", {}, ""), ("sr_filter", "sr_filter", {}, ""),
        ("review_cw0.01", "review", dict(c_w=0.1), "c_w/c=0.01"), ("review_cw0.1", "review", dict(c_w=1.0), "c_w/c=0.1"),
        ("review_cw1", "review", dict(c_w=10.0), "c_w/c=1"),
        ("stake_S10", "conserved", dict(S=100.0), "S/c=10"), ("stake_S100", "conserved", dict(S=1000.0), "S/c=100"),
        ("stake_rank_u1", "stake_rank", dict(S_unit=10.0), "unit/c=1"), ("stake_rank_u10", "stake_rank", dict(S_unit=100.0), "unit/c=10"),
        ("stake_rank_u100", "stake_rank", dict(S_unit=1000.0), "unit/c=100"),
        ("beta_cw0.01", "beta", dict(c_w=0.1), "c_w/c=0.01"), ("beta_cw0.1", "beta", dict(c_w=1.0), "c_w/c=0.1"),
        ("beta_cw1", "beta", dict(c_w=10.0), "c_w/c=1")]


def boot_idx(S):
    return np.random.default_rng(0).integers(0, S, size=(NB, S))


def ci_mean(x, idx):
    x = np.asarray(x, float); b = x[idx].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(len(x)))


def ci_ratio(num, den, idx, kind="ratio"):
    """Ratio of seed means with a bootstrap interval. kind: 'ratio' = num/den; None where den <= 0."""
    num = np.asarray(num, float); den = np.asarray(den, float)
    d = den.mean()
    if d <= 0:
        return None
    bn, bd = num[idx].mean(1), den[idx].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(bd > 0, bn / bd, np.inf)
    lo, hi = np.percentile(b, 2.5, method="lower"), np.percentile(b, 97.5, method="higher")
    f = lambda v: (float(v) if np.isfinite(v) else None)
    return dict(mean=float(num.mean() / d), lo=f(lo), hi=f(hi), n=int(len(num)))


def beta_raws():
    """Recast run 'beta_a2' of sim_milk.py in A2's raw format so that A2's Cfg reads it."""
    fs = sorted(glob.glob(os.path.join(HERE, "out", "raw_milk_seed*.json")))
    out = []
    for f in fs:
        d = json.load(open(f)); run = d["runs"]["beta_a2"]; rings = []
        for r in run["rings"]:
            c = np.asarray(r["counts"]); w = np.zeros_like(c); w[:, 0] = r["wash"]
            rings.append(dict(id=r["tag"], root=r["tag"], tag=r["tag"], m=r["m"], g=r["g"], counts=c.tolist(), wash=w.tolist(),
                              spend=[[10, r["spend"]]], rank_entry=[r["rank_traj"][0]], feasible=None, admitted_entry=None,
                              slot_cost=None, static=None, stake_level=None))
        out.append(dict(seed=d["seed"], runs={"beta_a2": dict(rings=rings, honest_zero_share=run["honest_zero_share"],
                                                               honest_quality=run["honest_quality"], ring_share=run["ring_fraud_share"])}))
    return out


def plan_scaling_check(n=20000):
    """The least-cost plan is invariant to a common rescaling of all fact prices, so C is linear in c."""
    from sim_profit import MSim, BUNDLES
    rng = np.random.default_rng(1); bad_cost = 0; bad_plan = 0; tested = 0
    for _ in range(n):
        base, u_h, u_s = rng.random() * 1e-3, rng.random() * 1e-3, rng.random() * 1e-3
        thr = base + rng.random() * 3e-3; m = int(rng.choice([1, 3, 10, 30])); topo = "star" if rng.random() < 0.7 else "clique"
        p0 = MSim.plan(base, u_h, u_s, m, thr, BUNDLES, topo)
        for lam in (0.01, 0.1, 10.0, 100.0):
            p1 = MSim.plan(base, u_h, u_s, m, thr, [(a, lam * b) for a, b in BUNDLES], topo)
            tested += 1
            bad_cost += not (p0[4] == p1[4] and abs(p1[0] - lam * p0[0]) <= 1e-9 * max(1.0, lam * p0[0]))
            bad_plan += (p0[1][0], p0[2][0], p0[3]) != (p1[1][0], p1[2][0], p1[3])
    return dict(n_cases=tested, n_cost_not_linear=int(bad_cost), n_plan_differs_at_equal_cost=int(bad_plan), scalings=[0.01, 0.1, 10.0, 100.0],
                note="a plan can differ only where two plans tie in cost (floating-point tie-break); the cost is then the same")


def main():
    raws = ap.load_raw("forest"); S = len(raws); idx = boot_idx(S)
    braws = beta_raws()
    ap.CONFIGS["beta"] = ("beta_a2", 0); ap.CONFIGS["beta_top3"] = ("beta_a2", 4)
    res = dict(label="SIMULATION SEEDED BY REAL DATA", world="forest", n_seeds=S, seeds=[r["seed"] for r in raws],
               c_unit_in_a2=C_UNIT, grids=dict(r=R_GRID.tolist(), p=P_GRID, tau=TAU_GRID, p_fine=P_FINE.tolist(), r_ref=R_REF),
               note="r = x/c. Ring m = 10, g = 10 (review, Beta and rank-by-stake rows: g = 0), ring-wide revocation, phi = 1, "
                    "40 rounds. Intervals: 95% percentile bootstrap over seeds, 2,000 resamples. Ratios are ratios of seed means.",
               mechanisms={})
    ip = {p: i for i, p in enumerate(P_GRID)}; it_ = {t: i for i, t in enumerate(TAU_GRID)}
    cache = {}
    for key, label, kw, par in MECH:
        src = braws if label.startswith("beta") else raws
        if not src:
            continue
        if label not in cache:
            cache[label] = (Cfg(src, label, 10, P_GRID), Cfg(src, label, 10, P_FINE))
        cf, ff = cache[label]
        ix = idx if len(src) == S else boot_idx(len(src))
        o = dict(config=label, params_a2_units=kw, params_normalised=par, n_seeds=len(src),
                 C_over_c=ci_mean(cf.C / C_UNIT, ix), share_seeds_attacking=float(cf.attack.mean()),
                 sel_per_round=ci_mean(cf.sel.mean(1), ix), sel_first10=float(cf.sel[:, :10].mean()), sel_last10=float(cf.sel[:, 30:].mean()))
        # cost in units of c at x = 0, shape (seeds, P, TAU)
        cost = -cf.profit(0.0, **kw) / C_UNIT; E = cf.ext["ring"]
        costf = -ff.profit(0.0, **kw) / C_UNIT; Ef = ff.ext["ring"]
        # r*(p, tau)
        rs = {}
        for p in P_GRID:
            for tau in TAU_GRID:
                i, j = ip[p], it_[tau]
                cm, em = cost[:, i, j].mean(), E[:, i, j].mean()
                if em <= 0:
                    rs[f"p={p:g},tau={tau}"] = dict(code="never_pays", r_star=None)
                elif cm <= 1e-12:
                    rs[f"p={p:g},tau={tau}"] = dict(code="pays_at_every_r", r_star=dict(mean=0.0, lo=0.0, hi=0.0, n=len(src)))
                else:
                    rs[f"p={p:g},tau={tau}"] = dict(code="ok", r_star=ci_ratio(cost[:, i, j], E[:, i, j], ix))
        o["r_star"] = rs
        # p*(tau; r) on the fine p grid
        pst = {}
        for j, tau in enumerate(TAU_GRID):
            vals, codes = [], []
            for r in R_GRID:
                v, code = pstar(P_FINE, (r * Ef[:, :, j] - costf[:, :, j]).mean(0)); vals.append(v); codes.append(code)
            pst[str(tau)] = dict(p_star=vals, code=codes)
        o["p_star_by_r"] = pst
        # cells of the paper's 42-cell grid with positive mean profit at r = 0.1, 1, 10
        o["cells_positive"] = {f"r={r:g}": int(((r * E - cost).mean(0) > 0).sum()) for r in R_REF}
        o["deterrence_region_p0.1"] = ("at p = 0.1 the mechanism deters for r <= r*(0.1, tau): "
                                       + ", ".join(f"tau={t}: " + ("every r" if rs[f"p=0.1,tau={t}"]["code"] == "never_pays" else
                                                                    "no r" if rs[f"p=0.1,tau={t}"]["code"] == "pays_at_every_r" else
                                                                    f"r <= {rs[f'p=0.1,tau={t}']['r_star']['mean']:.3g}") for t in TAU_GRID))
        # magnitudes at the reference cells
        mag = []
        for p, tau in REF:
            i, j = ip[p], it_[tau]
            e, c_ = E[:, i, j], cost[:, i, j]
            for r in R_REF:
                prof = r * e - c_
                mag.append(dict(p=p, tau=tau, r=r, expected_frauds=ci_mean(e, ix), profit_over_c=ci_mean(prof, ix),
                                spend_over_c=ci_mean(c_, ix), share_seeds_positive=float((prof > 0).mean()),
                                profit_per_unit_extracted=ci_ratio(prof, r * e, ix), return_on_spend=ci_ratio(prof, c_, ix) if c_.mean() > 1e-12 else None))
        o["magnitudes"] = mag
        res["mechanisms"][key] = o

    # ---- does the spend scale linearly in c?
    ver = dict(plan_invariance=plan_scaling_check())
    hi = lo = 0.0; share_hi = []
    cfc = cache["conserved"][0]
    for (c, sc_) in cfc.slot:
        sc_ = np.asarray(sc_, float); h_ = sc_[sc_ >= 100].sum(); hi += h_; lo += sc_[sc_ < 100].sum()
        if sc_.sum() > 0:
            share_hi.append(h_ / sc_.sum())
    ver["conserved_spend_composition"] = dict(
        share_of_spend_on_upper_bucket_bundles_priced_10c_or_11c=float(hi / max(hi + lo, 1e-9)),
        share_of_seeds_with_any_upper_bucket_bundle=float(np.mean(np.asarray(share_hi) > 0)),
        note="bundles (mass, price): (1.0, c), (1.2, 2c), (2.0, 10c), (2.2, 11c). C is linear in c when the upper-bucket "
             "payment fact stays at 10 c; that price ratio is a second assumption, separate from c.")
    ver["by_mechanism"] = {
        "conserved, tr_open1, tr_open2, sr_filter": "spend = purchased fact bundles only; linear in c (plan invariant to a common rescaling, checked above)",
        "raw, tr_fixed, eigentrust": "spend = 0 for every c (identities are free and facts do not enter the score)",
        "review, beta": "spend = c_w E[N_wash]; does not scale with c. N_wash does not depend on c. Normalised parameter: c_w / c",
        "stake + standing": "spend = C (linear in c) + S E[N_forfeit]; S does not scale with c. Normalised parameter: S / c",
        "rank by stake": "spend = stake unit price times units locked times forfeiture probability; no fact is bought. Normalised parameter: unit / c",
        "attack edges": "free in the harness (pi = 0); a priced attack edge would be a further separate price pi / c"}
    res["spend_scaling"] = ver

    # ---- Beta reputation in the A2 mechanism comparison (h = 0)
    if braws:
        cf, ff = cache["beta"]; ixb = boot_idx(len(braws))
        rk = np.array([ap.ring_of(sd["runs"]["beta_a2"], 2)["rank_entry"][0] for sd in braws])
        b = dict(n_seeds=len(braws), acquisition_cost_over_c=ci_mean(cf.C / C_UNIT, ixb), entry_share=float((rk <= 20).mean()),
                 rank_at_entry_median=float(np.median(rk)),
                 sel_first10=float(cf.sel[:, :10].mean()), sel_last10=float(cf.sel[:, 30:].mean()), sel_per_round=ci_mean(cf.sel.mean(1), ixb),
                 honest_delisted_share=ci_mean([sd["runs"]["beta_a2"]["honest_zero_share"] for sd in braws], ixb),
                 honest_quality=ci_mean([sd["runs"]["beta_a2"]["honest_quality"] for sd in braws], ixb),
                 ring_share_of_interactions=ci_mean([sd["runs"]["beta_a2"]["ring_share"] for sd in braws], ixb))
        i, j = ip[0.1], it_[2]
        b["wash_per_fraud_p0.1_tau2"] = float(cf.wash["ring"][:, i, j].mean() / max(cf.ext["ring"][:, i, j].mean(), 1e-9))
        b["wash_per_fraud_no_detection"] = float(sum(np.sum(ap.ring_of(sd["runs"]["beta_a2"], 2)["wash"]) for sd in braws) / max(cf.sel.sum(), 1))
        for nm, cw in (("c_w/c=0.01", 0.1), ("c_w/c=0.1", 1.0), ("c_w/c=1", 10.0)):
            cells = {f"x={x}": int((cf.profit(x, c_w=cw).mean(0) > 0).sum()) for x in (1, 10, 100)}
            ps = {f"x={x}": [dict(tau=t, **dict(zip(("p_star", "code"), pstar(P_FINE, ff.profit(x, c_w=cw).mean(0)[:, k])))) for k, t in enumerate(TAU_GRID)]
                  for x in (1, 10, 100)}
            pr = {f"tau={t}": ci_mean(cf.profit(10, c_w=cw)[:, ip[0.1], it_[t]], ixb) for t in (0, 2, 10)}
            b[nm] = dict(cells_positive_of_42=cells, p_star=ps, profit_p01_x10_a2_units=pr)
        # ring size
        b["by_ring_size"] = {}
        for m in SIZES:
            c20 = Cfg(braws, "beta", m, P_GRID); c3 = Cfg(braws, "beta_top3", m, P_GRID)
            b["by_ring_size"][f"m={m}"] = dict(sel_per_round_target20=float(c20.sel.mean()), sel_per_round_target3=float(c3.sel.mean()),
                                               wash_per_fraud_target20=float(c20.wash["ring"][:, i, j].mean() / max(c20.ext["ring"][:, i, j].mean(), 1e-9)),
                                               wash_per_fraud_target3=float(c3.wash["ring"][:, i, j].mean() / max(c3.ext["ring"][:, i, j].mean(), 1e-9)))
        res["beta_a2_comparison"] = b
        # the review score, for side-by-side reading
        cr = cache["review"][0]
        res["review_a2_reference"] = dict(sel_first10=float(cr.sel[:, :10].mean()), sel_last10=float(cr.sel[:, 30:].mean()),
                                          wash_per_fraud_p0_1_tau2=float(cr.wash["ring"][:, i, j].mean() / max(cr.ext["ring"][:, i, j].mean(), 1e-9)))
    with open(os.path.join(HERE, "results_xc.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    # flat dump
    L = []
    for key, o in res["mechanisms"].items():
        L.append(f"== {key} {o['params_normalised']} C/c={o['C_over_c']['mean']:.3g} [{o['C_over_c']['lo']:.3g}, {o['C_over_c']['hi']:.3g}] cells r=0.1/1/10: {list(o['cells_positive'].values())}")
        for p in (0.05, 0.1, 0.5):
            row = []
            for t in TAU_GRID:
                v = o["r_star"][f"p={p:g},tau={t}"]
                row.append("never" if v["code"] == "never_pays" else "0" if v["code"] == "pays_at_every_r" else
                           f"{v['r_star']['mean']:.3g} [{v['r_star']['lo']:.3g}, {(v['r_star']['hi'] if v['r_star']['hi'] is not None else float('inf')):.3g}]")
            L.append(f"   r*(p={p:g}; tau=0,1,2,5,10,20): " + " | ".join(row))
        for t in (0, 2, 10):
            L.append(f"   p*(tau={t}) at r=0.1/1/10: " + " / ".join(str(o["p_star_by_r"][str(t)]["p_star"][int(np.argmin(abs(R_GRID - r)))]) + ":" + o["p_star_by_r"][str(t)]["code"][int(np.argmin(abs(R_GRID - r)))] for r in R_REF))
        for g in o["magnitudes"]:
            f3 = lambda d: "--" if d is None else f"{d['mean']:.3g} [{d['lo'] if d['lo'] is None else round(d['lo'], 3)}, {d['hi'] if d['hi'] is None else round(d['hi'], 3)}]"
            L.append(f"   p=0.1 tau={g['tau']} r={g['r']:g}: E[frauds]={f3(g['expected_frauds'])} Pi/c={f3(g['profit_over_c'])} Pi/(xE)={f3(g['profit_per_unit_extracted'])} RoS={f3(g['return_on_spend'])} seeds+={g['share_seeds_positive']:.2f}")
    L.append("spend scaling: " + json.dumps(res["spend_scaling"]["plan_invariance"]) + " " + json.dumps(res["spend_scaling"]["conserved_spend_composition"]))
    if "beta_a2_comparison" in res:
        L.append("beta_a2: " + json.dumps(res["beta_a2_comparison"], default=float))
        L.append("review ref: " + json.dumps(res["review_a2_reference"]))
    open(os.path.join(HERE, "summary_xc.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:400]))


if __name__ == "__main__":
    main()
