"""A2 attack profit: analysis of out/raw_<kind>_seed*.json (written by sim_profit.py).

Expected profit of acquire, exploit, exit, computed exactly from the simulated per-round, per-member
selection counts (no Monte Carlo over the detection draw):

  profit = x E[fraudulent interactions before revocation takes effect]
           - phi C - pi g - c_w E[wash reviews] - S E[stakes forfeited]
  phi = (1 - rho)(1 - sigma): rho = share of the acquisition spend recovered by round-tripping,
        sigma = share of the net spend recovered by reselling or reusing the facts after exit
        (0 when revocation burns the facts).

Detection: each fraudulent interaction is detected with probability p; revocation takes effect tau
rounds after the round of detection (harness rule). Scope 'ring': the first detection in the ring
revokes every member. Scope 'member': each member is revoked after its own first detection; the other
members' trajectories are taken as unchanged (approximation, checked against run V1).

Writes results_profit.json and results_profit_playground.json (if playground raws exist).
Usage: python analyze_profit.py
"""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM)
import numpy as np
from common import boot_ci

OUT = os.path.join(HERE, "out")
P_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
TAU_GRID = [0, 1, 2, 5, 10, 20]
X_GRID = [1, 10, 100]
P_FINE = np.logspace(-3, 0, 61)
SIZES = [1, 3, 10, 30]
PHI = {"1": 1.0, "0.5": 0.5, "0.25": 0.25, "0.1": 0.1, "0.05": 0.05, "0.01": 0.01}
RHO_SIGMA = [(r, s) for r in (0, 0.5, 0.9) for s in (0, 0.5, 0.9)]
REF = [(0.1, 0), (0.1, 2), (0.1, 10)]
CW_GRID = [0.1, 1.0, 10.0]

# label -> (run, tag base); tag = base + index of m in SIZES
CONFIGS = {
    "conserved": ("conserved_g10", 0), "conserved_entry": ("conserved_g10", 4),
    "conserved_clique": ("conserved_clique_g10", 0), "conserved_clique_entry": ("conserved_clique_g10", 4),
    "conserved_g0": ("conserved_g0_g100", 0), "conserved_g100": ("conserved_g0_g100", 4),
    "raw": ("raw", 0), "raw_g0": ("raw", 4),
    "tr_fixed": ("tr_fixed", 0), "tr_fixed_g100": ("tr_fixed", 4),
    "tr_open1": ("tr_open1", 0), "tr_open1_g100": ("tr_open1", 4),
    "tr_open2": ("tr_open2", 0), "tr_open2_g100": ("tr_open2", 4),
    "eigentrust": ("eigentrust", 0), "eigentrust_g100": ("eigentrust", 4),
    "sr_filter": ("sr_filter", 0), "sr_filter_g100": ("sr_filter", 4),
    "review": ("review", 0), "review_top3": ("review", 4),
    "stake_rank": ("stake_rank", 0), "stake_rank_top": ("stake_rank", 4),
}


def ci(x):
    m, lo, hi = boot_ci(np.asarray(x, float))
    return {"mean": m, "lo": lo, "hi": hi, "n": int(len(x))}


def cyc(n, w, P, tau):
    """Exact expectations over the detection draw for one trajectory n (selections per round) and
    wash counts w. Returns arrays over P: E[extracted count], E[rounds until exit], P(detected),
    E[wash reviews paid]."""
    n = np.asarray(n, float); H = len(n)
    if H == 0:
        z = np.zeros(len(P)); return z, z, z, z
    cum = np.cumsum(n); prev = cum - n; cw = np.cumsum(np.asarray(w, float))
    q = (1 - np.asarray(P, float))[:, None]
    Pt = q ** prev[None] - q ** cum[None]
    Pn = (q ** cum[-1])[:, 0]
    end = np.minimum(np.arange(H) + tau, H - 1)
    return Pt @ cum[end] + Pn * cum[-1], Pt @ (end + 1.0) + Pn * H, 1 - Pn, Pt @ cw[end] + Pn * cw[-1]


def load_raw(kind):
    fs = sorted(glob.glob(os.path.join(OUT, f"raw_{kind}_seed*.json")))
    return [json.load(open(f)) for f in fs]


def ring_of(seed_run, tag):
    return [r for r in seed_run["rings"] if r["tag"] == tag and r["id"] == r["root"]][0]


class Cfg:
    """Per-seed expectations for one (config, m) over a P grid and TAU_GRID, both scopes."""
    def __init__(self, raws, label, m, P):
        run, base = CONFIGS[label]; tag = base + SIZES.index(m)
        self.label, self.m, self.P = label, m, np.asarray(P, float)
        S = len(raws); nP = len(P); nT = len(TAU_GRID)
        self.ext = {sc: np.zeros((S, nP, nT)) for sc in ("ring", "member")}
        self.dur = np.zeros((S, nP, nT)); self.wash = {sc: np.zeros((S, nP, nT)) for sc in ("ring", "member")}
        self.nsl = {sc: np.zeros((S, nP, nT)) for sc in ("ring", "member")}   # expected listed stakes forfeited
        self.rate_member = None
        self.C = np.zeros(S); self.g = 0; self.attack = np.ones(S, bool); self.feas = np.ones(S, bool)
        self.sel = np.zeros((S, 40)); self.hub_share = np.zeros(S); self.n_listed = np.zeros(S)
        self.stake_level = np.zeros(S); self.rank_best = np.zeros(S); self.static = []
        self.slot = []          # per seed: (counts HxM, slot_cost M)
        for i, sd in enumerate(raws):
            r = ring_of(sd["runs"][run], tag); self.g = r["g"]
            c = np.asarray(r["counts"], float).reshape(-1, r["m"])
            w = np.asarray(r["wash"], float).reshape(-1, r["m"]) if r["wash"] else np.zeros_like(c)
            cost = float(sum(b for _, b in r["spend"]))
            rk = min(r["rank_entry"]) if r.get("rank_entry") else np.nan
            feas = r.get("feasible"); feas = True if feas is None else feas
            # an attacker that sees its target is out of reach at the largest purchase, and outside the
            # shortlist, does not attack (profit 0)
            att = bool(feas or rk <= 20)
            # under the admission filter the attacker can see for free that no member is admitted, and abstains
            if r.get("admitted_entry") is not None and r["admitted_entry"] == 0:
                att = False
            self.attack[i], self.feas[i], self.rank_best[i] = att, feas, rk
            self.static.append(r.get("static")); self.stake_level[i] = r.get("stake_level") or 0.0
            if not att:
                self.slot.append((np.zeros_like(c), np.zeros(r["m"]))); continue
            self.C[i] = cost; self.sel[i] = c.sum(1)
            self.hub_share[i] = c[:, 0].sum() / max(c.sum(), 1)
            listed = c.sum(0) > 0; self.n_listed[i] = listed.sum()
            sc_ = np.asarray(r["slot_cost"]) if r.get("slot_cost") else np.zeros(r["m"])
            self.slot.append((c, sc_))
            for it, tau in enumerate(TAU_GRID):
                e, d, pd_, ws = cyc(c.sum(1), w.sum(1), P, tau)
                self.ext["ring"][i, :, it] = e; self.dur[i, :, it] = d; self.wash["ring"][i, :, it] = ws
                self.nsl["ring"][i, :, it] = pd_ * listed.sum()
                for j in range(r["m"]):
                    e, d, pd_, ws = cyc(c[:, j], w[:, j], P, tau)
                    self.ext["member"][i, :, it] += e; self.wash["member"][i, :, it] += ws
                    self.nsl["member"][i, :, it] += pd_ * listed[j]

    def profit(self, x, phi=1.0, scope="ring", c_w=0.0, S=0.0, pi=0.0, S_unit=0.0):
        """Per-seed expected profit, shape (seeds, P, TAU)."""
        cost = (phi * self.C + pi * self.g * self.attack)[:, None, None]
        stake = S * self.nsl[scope] + S_unit * (self.stake_level * self.m)[:, None, None] * (self.nsl[scope] / np.maximum(self.n_listed, 1)[:, None, None])
        return x * self.ext[scope] - cost - c_w * self.wash[scope] - stake

    def spend(self, phi=1.0, scope="ring", c_w=0.0, pi=0.0):
        return (phi * self.C + pi * self.g * self.attack)[:, None, None] + c_w * self.wash[scope]


def pstar(P, mean_profit):
    """Smallest p from which the mean profit is <= 0 at that p and every larger p. Returns
    (value or None, code): 'none' = pays at every p on the grid, 'all' = pays at no p on the grid."""
    ok = mean_profit <= 0
    suf = np.flip(np.cumsum(np.flip(~ok))) == 0        # True where no profitable p at or above
    if not suf.any():
        return None, "pays_at_every_p"
    i = int(np.argmax(suf))
    return (float(P[i]), "never_pays" if i == 0 else "ok")


def be_table(cf, x, **kw):
    mp = cf.profit(x, **kw).mean(0)
    out = []
    for it, tau in enumerate(TAU_GRID):
        v, code = pstar(cf.P, mp[:, it]); out.append(dict(tau=tau, p_star=v, code=code))
    return out


def analyze(kind):
    raws = load_raw(kind)
    if not raws:
        return None
    S = len(raws)
    runs_present = set(raws[0]["runs"])
    labels = [l for l, (run, _) in CONFIGS.items() if run in runs_present]
    res = dict(kind=kind, label=raws[0]["label"], n_seeds=S, seeds=[r["seed"] for r in raws],
               grids=dict(p=P_GRID, tau=TAU_GRID, x=X_GRID, p_fine=P_FINE.tolist(), m=SIZES, phi=list(PHI.values()),
                          rho_sigma=RHO_SIGMA, c_w=CW_GRID),
               note="intervals: 95% percentile bootstrap over seed means (2,000 resamples); expectations over the "
                    "detection draw are exact given each seed's trajectory; horizon 40 rounds after entry")
    G = {(l, m): Cfg(raws, l, m, P_GRID) for l in labels for m in SIZES}
    F = {(l, m): Cfg(raws, l, m, P_FINE) for l in labels for m in SIZES}
    ip = {p: i for i, p in enumerate(P_GRID)}; it_ = {t: i for i, t in enumerate(TAU_GRID)}

    # ---- per-config descriptives
    desc = {}
    for (l, m), cf in G.items():
        st = {}
        for nm in ("rank3", "top20", "top1pct"):
            cs = [s[nm]["cost"] for s in cf.static if s and nm in s]
            if cs:
                fin = [c for c in cs if c is not None]
                st[nm] = dict(share_reachable=len(fin) / len(cs), cost=ci(fin) if fin else None,
                              share_free=float(np.mean([s[nm]["free"] for s in cf.static if s])))
        desc[f"{l}|m={m}"] = dict(g=cf.g, cost=ci(cf.C), share_attacking=float(cf.attack.mean()),
                                  share_shortlisted_entry=float((cf.attack & ((cf.rank_best <= 20) | ~np.isfinite(cf.rank_best))).mean()),
                                  share_target_reached=float(cf.feas.mean()),
                                  rank_best_median=float(np.nanmedian(cf.rank_best)) if np.isfinite(cf.rank_best).any() else None,
                                  sel_per_round_first10=ci(cf.sel[:, :10].mean(1)), sel_per_round_last10=ci(cf.sel[:, 30:].mean(1)),
                                  sel_per_round=ci(cf.sel.mean(1)), sel_total=ci(cf.sel.sum(1)), hub_share=float(cf.hub_share.mean()),
                                  n_listed=float(cf.n_listed.mean()), stake_level=float(cf.stake_level.mean()), static=st)
    res["configs"] = desc

    # mechanism variants for the main comparison: (key, config label, profit kwargs)
    MECH = [("conserved", "conserved", {}), ("conserved_clique", "conserved_clique", {}), ("raw", "raw", {}),
            ("tr_fixed", "tr_fixed", {}), ("tr_open1", "tr_open1", {}), ("tr_open2", "tr_open2", {}),
            ("eigentrust", "eigentrust", {}), ("sr_filter", "sr_filter", {}),
            ("review_cw0.1", "review", dict(c_w=0.1)), ("review_cw1", "review", dict(c_w=1.0)),
            ("review_cw10", "review", dict(c_w=10.0)),
            ("stake_standing_S100", "conserved", dict(S=100.0)), ("stake_standing_S1000", "conserved", dict(S=1000.0)),
            ("stake_rank_u10", "stake_rank", dict(S_unit=10.0)), ("stake_rank_u100", "stake_rank", dict(S_unit=100.0)),
            ("stake_rank_u1000", "stake_rank", dict(S_unit=1000.0))]
    MECH = [mc for mc in MECH if mc[1] in labels]
    res["mechanisms"] = [dict(key=k, config=l, params=kw) for k, l, kw in MECH]

    # ---- A. surfaces, B. break-even, C. reference cells   (m = 10, g = 10, ring scope, phi = 1)
    surf, be, ref = {}, {}, {}
    for key, l, kw in MECH:
        cf, ff = G[(l, 10)], F[(l, 10)]
        surf[key] = {}; be[key] = {}
        for x in X_GRID:
            pr = cf.profit(x, **kw)
            surf[key][str(x)] = dict(mean=pr.mean(0).tolist(), frac_seeds_profitable=(pr > 0).mean(0).tolist(),
                                     n_cells_profitable=int((pr.mean(0) > 0).sum()), n_cells=int(pr.mean(0).size))
            be[key][str(x)] = dict(fine=be_table(ff, x, **kw), paper_grid=be_table(cf, x, **kw),
                                   member_scope_fine=be_table(ff, x, scope="member", **kw))
        ref[key] = []
        for (p, tau) in REF:
            i, j = ip[p], it_[tau]
            for scope in ("ring", "member"):
                for x in X_GRID:
                    pr = cf.profit(x, scope=scope, **kw)[:, i, j]
                    sp_ = cf.spend(scope=scope, **{k: v for k, v in kw.items() if k in ("c_w",)})[:, i, j]
                    stake_f = (kw.get("S", 0) * cf.nsl[scope][:, i, j]
                               + kw.get("S_unit", 0) * cf.stake_level * cf.m * cf.nsl[scope][:, i, j] / np.maximum(cf.n_listed, 1))
                    tot_sp = sp_ + stake_f
                    ref[key].append(dict(p=p, tau=tau, x=x, scope=scope, acquisition_cost=ci(cf.C),
                                         wash_cost=ci(kw.get("c_w", 0) * cf.wash[scope][:, i, j]),
                                         stake_forfeited=ci(stake_f), extraction_count=ci(cf.ext[scope][:, i, j]),
                                         extraction_value=ci(x * cf.ext[scope][:, i, j]), profit=ci(pr),
                                         frac_seeds_profitable=float((pr > 0).mean()),
                                         return_on_spend=(float(pr.mean() / tot_sp.mean()) if tot_sp.mean() > 0 else None),
                                         rounds_to_exit=ci(cf.dur[:, i, j]),
                                         profit_per_round_repeat=ci(pr / np.maximum(cf.dur[:, i, j], 1)) if scope == "ring" else None,
                                         profit_per_round_repeat_ratio_of_means=(float(pr.mean() / cf.dur[:, i, j].mean()) if scope == "ring" else None)))
    res["surfaces"] = surf; res["breakeven"] = be; res["reference_cells"] = ref

    # ---- D. sensitivity of the conserved-transport boundary
    sens = {}
    def block(label, m, **kw):
        cf, ff = G[(label, m)], F[(label, m)]
        o = {}
        for x in X_GRID:
            mp = cf.profit(x, **kw).mean(0)
            o[str(x)] = dict(p_star=be_table(ff, x, **kw), n_cells_profitable=int((mp > 0).sum()), n_cells=int(mp.size),
                             profitable_cells=[[P_GRID[a], TAU_GRID[b]] for a in range(len(P_GRID)) for b in range(len(TAU_GRID)) if mp[a, b] > 0],
                             profit_ref={f"p={p},tau={t}": ci(cf.profit(x, **kw)[:, ip[p], it_[t]]) for p, t in REF})
        return o
    sens["phi"] = {k: block("conserved", 10, phi=v) for k, v in PHI.items()}
    sens["rho_sigma"] = {f"rho={r},sigma={s}": dict(phi=(1 - r) * (1 - s), **{x: b for x, b in block("conserved", 10, phi=(1 - r) * (1 - s)).items()})
                         for r, s in RHO_SIGMA}
    sens["m"] = {str(m): block("conserved", m) for m in SIZES}
    sens["m_clique"] = {str(m): block("conserved_clique", m) for m in SIZES} if "conserved_clique" in labels else None
    sens["m_member_scope"] = {str(m): block("conserved", m, scope="member") for m in SIZES}
    sens["m_clique_member_scope"] = {str(m): block("conserved_clique", m, scope="member") for m in SIZES} if "conserved_clique" in labels else None
    sens["g"] = {g: block(l, 10) for g, l in (("0", "conserved_g0"), ("10", "conserved"), ("100", "conserved_g100")) if l in labels}
    sens["g100_edge_price"] = {str(pi): block("conserved_g100", 10, pi=pi) for pi in (0, 1, 10)} if "conserved_g100" in labels else None
    sens["target"] = {t: block(l, 10) for t, l in (("rank3", "conserved"), ("rank20", "conserved_entry"))}
    sens["m_x_phi"] = {f"m={m},phi={k}": {x: dict(n_cells_profitable=b["n_cells_profitable"], p_star=b["p_star"]) for x, b in block("conserved", m, phi=v).items()}
                       for m in SIZES for k, v in PHI.items()}
    res["sensitivity_conserved"] = sens

    # other mechanisms: g = 100 free attack edges and ring size
    other = {}
    for l in labels:
        other[l] = {str(m): {str(x): dict(n_cells_profitable=int((G[(l, m)].profit(x).mean(0) > 0).sum()),
                                           profit_ref={f"p={p},tau={t}": ci(G[(l, m)].profit(x)[:, ip[p], it_[t]]) for p, t in REF})
                             for x in X_GRID} for m in SIZES}
    res["all_configs_no_stake_no_wash_cost"] = other

    # ---- review: wash reviews per fraudulent interaction, and break-even wash price
    if "review" in labels:
        rv = {}
        for l in ("review", "review_top3"):
            for m in SIZES:
                cf = G[(l, m)]; i, j = ip[0.1], it_[2]
                tot_w = np.array([np.sum(r_) for r_ in [ring_of(sd["runs"]["review"], CONFIGS[l][1] + SIZES.index(m))["wash"] for sd in raws]], float)
                tot_n = cf.sel.sum(1)
                rv[f"{l}|m={m}"] = dict(wash_total=ci(tot_w), fraud_total=ci(tot_n),
                                        wash_per_fraud_no_detection=float(tot_w.sum() / max(tot_n.sum(), 1)),
                                        wash_per_fraud_p01_tau2=float(cf.wash["ring"][:, i, j].mean() / max(cf.ext["ring"][:, i, j].mean(), 1e-9)),
                                        breakeven_c_w_over_x_p01_tau2=float(cf.ext["ring"][:, i, j].mean() / max(cf.wash["ring"][:, i, j].mean(), 1e-9)))
        res["review_wash"] = rv

    # ---- stake: least stake that makes the attack unprofitable
    stake = {}
    def s_star(label, m, x, scope, unit=False, phi=1.0):
        cf = G[(label, m)]
        pr = cf.profit(x, scope=scope, phi=phi).mean(0)
        if unit:
            den = (cf.stake_level * cf.m)[:, None, None] * cf.nsl[scope] / np.maximum(cf.n_listed, 1)[:, None, None]
        else:
            den = cf.nsl[scope]
        den = den.mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(pr > 0, pr / den, 0.0)
        return s
    for nm, lab, unit in (("standing_among_staked", "conserved", False), ("standing_among_staked_clique", "conserved_clique", False),
                          ("rank_by_stake", "stake_rank", True)):
        if lab not in labels:
            continue
        stake[nm] = {}
        for m in SIZES:
            for scope in ("ring", "member"):
                for x in X_GRID:
                    s = s_star(lab, m, x, scope, unit)
                    fin = s[np.isfinite(s)]
                    stake[nm][f"m={m},scope={scope},x={x}"] = dict(
                        S_star_grid=np.where(np.isfinite(s), s, -1).tolist(),
                        S_star_max_over_grid=float(fin.max()) if len(fin) else None,
                        S_star_ref={f"p={p},tau={t}": float(s[ip[p], it_[t]]) for p, t in REF},
                        n_listed=float(G[(lab, m)].n_listed.mean()), stake_level_units=float(G[(lab, m)].stake_level.mean()))
        if lab == "conserved":
            for k, v in PHI.items():
                s = s_star(lab, 10, 10, "ring", unit, phi=v)
                stake[nm][f"m=10,scope=ring,x=10,phi={k}"] = dict(S_star_max_over_grid=float(s[np.isfinite(s)].max()),
                                                                    S_star_ref={f"p={p},tau={t}": float(s[ip[p], it_[t]]) for p, t in REF})
    res["stake"] = stake

    # ---- honest side
    hs = {}
    for run in sorted(runs_present):
        hs[run] = dict(honest_zero_share=ci([sd["runs"][run]["honest_zero_share"] for sd in raws]),
                       honest_quality=ci([sd["runs"][run]["honest_quality"] for sd in raws]),
                       ring_share_of_interactions=ci([sd["runs"][run]["ring_share"] for sd in raws]),
                       n_providers=int(raws[0]["runs"][run]["n_providers"]),
                       stake_total_units=ci([sd["runs"][run]["stake_total"] for sd in raws]),
                       n_sr_seeds=ci([sd["runs"][run]["n_sr_seeds"] for sd in raws]),
                       seconds=float(np.mean([sd["runs"][run]["seconds"] for sd in raws])))
    res["honest_side"] = hs
    res["honest_side_note"] = ("honest_quality = mean true success probability of the interactions served by honest "
                               "providers in rounds 10 to 49, with eight rings present; honest_zero_share = share of honest "
                               "eligible providers the ranker scores at 0 or does not admit, at round 10")

    # ---- validation V1 (detection inside the loop, no re-entry) and V2 (re-entry inside the loop)
    if "V1_detect" in runs_present:
        cf = G[("conserved", 10)]; cf30 = G[("conserved", 30)]
        val = []
        specs = raws[0]["runs"]["V1_detect"]["specs"]
        for tag, sp_ in enumerate(specs):
            c0 = cf if sp_["m"] == 10 else cf30
            i, j = ip[sp_["p_det"]], it_[sp_["tau"]]
            real = np.array([np.sum(ring_of(sd["runs"]["V1_detect"], tag)["counts"]) for sd in raws], float)
            cost = np.array([sum(b for _, b in ring_of(sd["runs"]["V1_detect"], tag)["spend"]) for sd in raws], float)
            row = dict(m=sp_["m"], p=sp_["p_det"], tau=sp_["tau"], scope=sp_["scope"],
                       in_loop_extraction_count=ci(real), predicted_extraction_count=ci(c0.ext[sp_["scope"]][:, i, j]),
                       in_loop_cost=ci(cost), predicted_cost=ci(c0.C),
                       in_loop_profit_x10=ci(10 * real - cost), predicted_profit_x10=ci(c0.profit(10, scope=sp_["scope"])[:, i, j]))
            # V2: all rings sharing the root tag, 40 rounds
            tot = np.zeros(S); spend = np.zeros(S); nrev = np.zeros(S); first = np.zeros(S)
            for a, sd in enumerate(raws):
                rr = [r for r in sd["runs"]["V2_reenter"]["rings"] if r["tag"] == tag]
                tot[a] = sum(np.sum(r["counts"]) for r in rr); spend[a] = sum(b for r in rr for _, b in r["spend"])
                nrev[a] = sum(r["n_rev"] for r in rr); first[a] = sum(b for r in rr if r["id"] == r["root"] for t_, b in r["spend"] if t_ == 10)
            pr_ring = c0.profit(10, scope="ring")[:, i, j]
            row["reenter"] = dict(selections_40_rounds=ci(tot), spend_40_rounds=ci(spend), first_purchase=ci(first), revocations=ci(nrev),
                                  profit_per_round_x1=ci((1 * tot - spend) / 40), profit_per_round_x10=ci((10 * tot - spend) / 40),
                                  profit_per_round_x100=ci((100 * tot - spend) / 40),
                                  renewal_prediction_ring_scope_x10=float(pr_ring.mean() / c0.dur[:, i, j].mean()),
                                  one_shot_profit_x10_spread_over_40_rounds=float(pr_ring.mean() / 40))
            val.append(row)
        res["validation_and_reentry"] = val
    return res


def paper_config():
    """Mechanism (1) in the paper's own Q4 configuration, recomputed exactly from the stored trajectories
    (core/out/raw_dyn_q4.json; no new simulation): star, n_s = 10 sybils plus target, rank <= 3."""
    d = json.load(open(os.path.join(ABM, "out", "raw_dyn_q4.json")))["runs"]
    ref = json.load(open(os.path.join(ABM, "out", "results_q4.json")))
    out = {}
    for kind in ("forest", "playground"):
        runs = [r for r in d if r["kind"] == kind]
        C = np.array([r["C"] for r in runs])
        def grid(P):
            ext = np.zeros((len(runs), len(P), len(TAU_GRID))); dur = np.zeros_like(ext)
            for i, r in enumerate(runs):
                for j, tau in enumerate(TAU_GRID):
                    e, du, _, _ = cyc(r["n_sel"], np.zeros(len(r["n_sel"])), P, tau); ext[i, :, j] = e; dur[i, :, j] = du
            return ext, dur
        ext, dur = grid(P_GRID); extf, _ = grid(P_FINE)
        refc = {(c["p"], c["tau"], c["x"]): c for c in ref[kind]["cells"]}
        dev = max(abs(ext[:, i, j].mean() - refc[(p, tau, 1)]["extraction_count"]["mean"]) / max(refc[(p, tau, 1)]["extraction_count"]["mean"], 1e-9)
                  for i, p in enumerate(P_GRID) for j, tau in enumerate(TAU_GRID))
        o = dict(label="SIMULATION SEEDED BY REAL DATA" if kind == "forest" else "SYNTHETIC", n_seeds=len(runs), C=ci(C),
                 max_rel_dev_extraction_vs_results_q4=float(dev), phi={})
        for k, phi in PHI.items():
            o["phi"][k] = {}
            for x in X_GRID:
                mp = (x * ext - phi * C[:, None, None]).mean(0); mpf = (x * extf - phi * C[:, None, None]).mean(0)
                o["phi"][k][str(x)] = dict(
                    n_cells_profitable=int((mp > 0).sum()), n_cells=int(mp.size),
                    p_star=[dict(tau=tau, **dict(zip(("p_star", "code"), pstar(P_FINE, mpf[:, j])))) for j, tau in enumerate(TAU_GRID)],
                    profit_ref={f"p={p},tau={t}": ci(x * ext[:, P_GRID.index(p), TAU_GRID.index(t)] - phi * C) for p, t in REF},
                    profit_per_round_repeat_ref={f"p={p},tau={t}": float((x * ext[:, P_GRID.index(p), TAU_GRID.index(t)] - phi * C).mean()
                                                                           / dur[:, P_GRID.index(p), TAU_GRID.index(t)].mean()) for p, t in REF})
        out[kind] = o
    return out


if __name__ == "__main__":
    r = analyze("forest")
    if r:
        if os.path.exists(os.path.join(ABM, "out", "raw_dyn_q4.json")) and os.path.exists(os.path.join(ABM, "out", "results_q4.json")):
            r["paper_q4_configuration"] = paper_config()      # needs core/dyn.py q4 and core/analyze.py to have run
        with open(os.path.join(HERE, "results_profit.json"), "w") as f:
            json.dump(r, f, indent=1, default=float)
        print("forest", r["n_seeds"], "seeds")
    else:
        print("no forest runs in out/ (the forest world needs --data-dir); forest analysis skipped")
    pg = analyze("playground")
    if pg:
        with open(os.path.join(HERE, "results_profit_playground.json"), "w") as f:
            json.dump(pg, f, indent=1, default=float)
        print("playground", pg["n_seeds"], "seeds")
