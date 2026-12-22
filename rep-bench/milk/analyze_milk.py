"""A8 task 2 (build-then-milk attacker) and task 3 (endogenous detector): analysis of out/raw_milk_seed*.json.

All numbers: SIMULATION SEEDED BY REAL DATA (forest world). Expectations over the detection draw are exact
given each seed's trajectory (A2's enumeration, applied to the fraud phase only: detection applies to
fraudulent interactions). Profit in units of the price c of one fact, r = x / c:

  Pi / c = r E[N_fraud] - C/c - (k_h/c) N_honest - (c_w/c) (N_wash,build + E[N_wash,fraud]) - (S/c) P(detected) n_listed

Honest service earns nothing (no fee revenue is modelled). Ring-wide revocation, phi = 1, horizon 40
rounds after the start of defection. Replicate rings of one configuration in one seed are averaged.
Intervals: 95% percentile bootstrap over seeds, 2,000 resamples.

Writes results_milk.json and summary_milk.txt. Usage: python analyze_milk.py
"""
import os, sys, json, glob, warnings
HERE = os.path.dirname(os.path.abspath(__file__))
A2 = os.path.normpath(os.path.join(HERE, "..", "attack_profit"))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM); sys.path.insert(0, A2)
import numpy as np
from analyze_profit import cyc, P_FINE

C_UNIT = 10.0
HOR = 40
P_REF = [0.05, 0.1, 0.5]; TAU_REF = [0, 2, 10]; R_REF = [0.1, 1.0, 10.0]; KH = [0.0, 0.1]      # k_h / c
TAU_ALL = [0, 1, 2, 5, 10, 20]
CONF = [(0, None), (20, 0.5), (20, 0.9), (50, 0.5), (50, 0.9)]
# key, run, c_w/c, S/c
VARIANTS = [("conserved", "conserved", 0.0, 0.0), ("stake_S10", "conserved", 0.0, 10.0),
            ("review_cw0.01", "review", 0.01, 0.0), ("review_cw0.1", "review", 0.1, 0.0),
            ("beta_cw0.01", "beta", 0.01, 0.0), ("beta_cw0.1", "beta", 0.1, 0.0),
            ("tr_fixed", "tr_fixed", 0.0, 0.0), ("sr_filter", "sr_filter", 0.0, 0.0),
            ("review_nw_cw0.01", "review_nw", 0.01, 0.0), ("review_nw_cw0.1", "review_nw", 0.1, 0.0),
            ("beta_nw_cw0.01", "beta_nw", 0.01, 0.0), ("beta_nw_cw0.1", "beta_nw", 0.1, 0.0)]
NB = 2000


def ci(x, idx):
    x = np.asarray(x, float); b = np.nanmean(x[idx], 1)
    return dict(mean=float(np.nanmean(x)), lo=float(np.nanpercentile(b, 2.5)), hi=float(np.nanpercentile(b, 97.5)), n=int(np.isfinite(x).sum()))


def ratio(num, den, idx):
    num = np.asarray(num, float); den = np.asarray(den, float)
    if den.mean() <= 0:
        return None
    bn, bd = num[idx].mean(1), den[idx].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(bd > 0, bn / bd, np.inf)
    f = lambda v: (float(v) if np.isfinite(v) else None)
    return dict(mean=float(num.mean() / den.mean()), lo=f(np.percentile(b, 2.5, method="lower")), hi=f(np.percentile(b, 97.5, method="higher")))


class Ring:
    """Quantities of one ring; P = detection probabilities, TAU = delays."""
    def __init__(self, r, mech, P, TAU):
        h = r["h"]; c = np.asarray(r["counts"], float)                 # rounds x members, index 0 = round of entry
        w = np.asarray(r["wash"], float) if r["wash"] else np.zeros(len(c))
        tot = c.sum(1); self.h = h
        self.rank_entry = r["rank_traj"][0]; self.rank_defect = r["rank_traj"][h]
        self.admit_entry = r["admit_traj"][0]; self.admit_defect = r["admit_traj"][h]; self.admit_max = max(r["admit_traj"][:h + HOR])
        fr = tot[h:h + HOR]; assert len(fr) == HOR
        any_sel = tot[:h + HOR].sum() > 0
        if mech == "conserved":
            att = bool(r["feasible"] or (0 < self.rank_entry <= 20))
        elif mech == "sr_filter":
            att = bool(any_sel)            # as in A2: a ring that is never listed sees it for free and does not buy
        else:
            att = True
        self.attack = att
        self.C = r["spend"] / C_UNIT if att else 0.0
        z = 0.0 if not att else 1.0
        self.Nh = z * tot[:h].sum(); self.succ_h = z * float(np.sum(r["succ"][:h]))
        self.sel_h_last5 = z * tot[max(h - 5, 0):h].mean() if h > 0 else np.nan
        self.sel_h_all = z * tot[:h].mean() if h > 0 else np.nan
        self.sel_f1 = z * fr[0]; self.sel_f10 = z * fr[:10].mean(); self.sel_f40 = z * fr.mean(); self.sel_fl10 = z * fr[30:].mean()
        self.fr = z * fr
        self.Wh = z * w[:h].sum(); wf = z * w[h:h + HOR]
        self.listed = z * float((c[:h + HOR].sum(0) > 0).sum())
        self.hub_share = float(c[h:h + HOR, 0].sum() / max(fr.sum(), 1))
        nP, nT = len(P), len(TAU)
        self.E = np.zeros((nP, nT)); self.dur = np.zeros((nP, nT)); self.pdet = np.zeros((nP, nT)); self.Wf = np.zeros((nP, nT))
        for j, tau in enumerate(TAU):
            self.E[:, j], self.dur[:, j], self.pdet[:, j], self.Wf[:, j] = cyc(self.fr, wf, P, tau)
        # endogenous detector (passive flags; ring-wide revocation tau rounds after the first flag of any member)
        fl = [t - r["born"] for t in r["flag_rounds"]]
        self.first_flag = fl[0] if fl else None
        self.flag_in_build = bool(fl and fl[0] < h)
        self.endo_E = np.zeros(nT); self.endo_Nh = np.zeros(nT); self.endo_dur = np.zeros(nT)
        for j, tau in enumerate(TAU):
            rev = (fl[0] + tau + 1) if fl else 10 ** 9
            self.endo_E[j] = z * tot[h:min(max(rev, h), h + HOR)].sum()
            self.endo_Nh[j] = z * tot[:min(h, rev)].sum()
            self.endo_dur[j] = min(rev, h + HOR)
        # the same with flags raised in the build phase ignored (detector looks at the ring only once it defects)
        fl2 = [f for f in fl if f >= h]
        self.endo2_E = np.zeros(nT)
        for j, tau in enumerate(TAU):
            rev = (fl2[0] + tau + 1) if fl2 else 10 ** 9
            self.endo2_E[j] = z * tot[h:min(rev, h + HOR)].sum()
        self.flag_delay = (fl2[0] - h) if fl2 else None


ATTRS = ["C", "Nh", "succ_h", "sel_h_last5", "sel_h_all", "sel_f1", "sel_f10", "sel_f40", "sel_fl10", "Wh", "listed", "hub_share",
         "E", "dur", "pdet", "Wf", "endo_E", "endo_Nh", "endo_dur", "endo2_E", "attack", "admit_entry", "admit_defect", "admit_max"]


def collect(raws, mech, h, qh, P, TAU):
    """Per-seed means over the replicate rings of configuration (h, qh)."""
    out = {a: [] for a in ATTRS}; cpool = []; ranks_e, ranks_d, flagb, fdelay = [], [], [], []
    for sd in raws:
        allr = [Ring(r, mech, P, TAU) for r in sd["runs"][mech]["rings"]]
        rr = [x for x, r in zip(allr, sd["runs"][mech]["rings"]) if r["h"] == h and r["qh"] == qh]
        for a in ATTRS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out[a].append(np.nanmean([np.asarray(getattr(x, a), float) for x in rr], 0))
        cpool.append(np.mean([x.C for x in allr]))
        ranks_e += [x.rank_entry for x in rr]; ranks_d += [x.rank_defect for x in rr]
        flagb += [x.flag_in_build for x in rr]; fdelay += [x.flag_delay for x in rr]
    o = {a: np.asarray(v, float) for a, v in out.items()}
    # the purchase is made at entry, before h matters: every ring of a mechanism has the same expected spend, so the
    # per-seed mean over all eight rings is used for every h (removes the noise of which intent a configuration drew)
    o["C_own"] = o["C"]; o["C"] = np.asarray(cpool, float)
    o["rank_entry_all"] = np.asarray(ranks_e); o["rank_defect_all"] = np.asarray(ranks_d)
    o["flag_in_build"] = float(np.mean(flagb)); o["flag_delay"] = [f for f in fdelay if f is not None]; o["n_rings"] = len(ranks_e)
    return o


def profit(o, r, kh, cw, S, pi=None, ti=None):
    """Per-seed Pi / c, shape (seeds, P, TAU)."""
    b = lambda v: v[:, None, None]
    return r * o["E"] - b(o["C"]) - kh * b(o["Nh"]) - cw * (b(o["Wh"]) + o["Wf"]) - S * o["pdet"] * b(o["listed"])


def cost(o, kh, cw, S):
    return -profit(o, 0.0, kh, cw, S)


def med(a):
    a = np.asarray(a, float); a = a[a > 0]
    return float(np.median(a)) if len(a) else None


def main():
    raws = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "out", "raw_milk_seed*.json")))]
    for sd in raws:
        fx = os.path.join(HERE, "out", f"raw_milkx_seed{sd['seed']:02d}.json")
        if os.path.exists(fx):
            sd["runs"].update(json.load(open(fx))["runs"])
    have_x = all("review_nw" in sd["runs"] for sd in raws)
    S_ = len(raws); idx = np.random.default_rng(0).integers(0, S_, size=(NB, S_))
    P = np.array(P_REF + [1.0]); ip = {p: i for i, p in enumerate(P_REF)}; it_ = {t: i for i, t in enumerate(TAU_ALL)}
    res = dict(label="SIMULATION SEEDED BY REAL DATA", world="forest", n_seeds=S_, seeds=[r["seed"] for r in raws],
               grids=dict(p=P_REF, tau=TAU_REF, r=R_REF, kh_over_c=KH, h=[0, 20, 50], q_h=[0.5, 0.9]),
               note="ring m = 10, g = 10, hub ring, entry at round 10 with A2's least-cost purchase (target rank 3; review and Beta: wash "
                    "reviews hold rank 20, in the build phase too); h rounds of honest service at success probability q_h; then 40 rounds of "
                    "defection. Two rings per seed for h = 0 and for q_h = 0.9, one for q_h = 0.5. Profit in units of c; k_h/c = 0.1 is "
                    "k_h = 1 price unit at c = 10.", variants={})
    data = {}
    for mech in ("conserved", "review", "beta", "tr_fixed", "sr_filter") + (("review_nw", "beta_nw") if have_x else ()):
        for h, qh in CONF:
            data[(mech, h, qh)] = collect(raws, mech, h, qh, P, TAU_ALL)
    L = []
    for key, mech, cw, S in VARIANTS:
        if (mech, 0, None) not in data:
            continue
        V = {}
        base = data[(mech, 0, None)]
        for h, qh in CONF:
            o = data[(mech, h, qh)]
            d = dict(h=h, q_h=qh, n_rings=o["n_rings"], share_attacking=float(o["attack"].mean()),
                     C_over_c=ci(o["C"], idx), C_over_c_own_rings=ci(o["C_own"], idx),
                     rank_at_entry_median=med(o["rank_entry_all"]), rank_at_defection_median=med(o["rank_defect_all"]),
                     share_rings_in_shortlist_at_entry=float(np.mean((o["rank_entry_all"] > 0) & (o["rank_entry_all"] <= 20))),
                     share_rings_in_shortlist_at_defection=float(np.mean((o["rank_defect_all"] > 0) & (o["rank_defect_all"] <= 20))),
                     share_members_admitted_at_entry=float(o["admit_entry"].mean()), share_members_admitted_at_defection=float(o["admit_defect"].mean()),
                     share_members_admitted_max=float(o["admit_max"].mean()),
                     honest_selections_per_round_last5=ci(o["sel_h_last5"], idx) if h > 0 else None,
                     honest_selections_per_round=ci(o["sel_h_all"], idx) if h > 0 else None,
                     honest_interactions_total=ci(o["Nh"], idx), honest_success_rate=float(o["succ_h"].sum() / max(o["Nh"].sum(), 1)) if h > 0 else None,
                     fraud_selections_first_round=ci(o["sel_f1"], idx), fraud_selections_per_round_first10=ci(o["sel_f10"], idx),
                     fraud_selections_per_round=ci(o["sel_f40"], idx), fraud_selections_per_round_last10=ci(o["sel_fl10"], idx),
                     wash_build_total=ci(o["Wh"], idx), members_listed=float(o["listed"].mean()), hub_share=float(o["hub_share"].mean()),
                     cells=[], r_star={})
            nb = dict(better=0, better_sig=0, worse_sig=0, n=0)
            per_kh = {str(k): dict(better=0, better_sig=0, worse_sig=0, n=0) for k in KH}
            for kh in KH:
                for p in P_REF:
                    for tau in TAU_REF:
                        i, j = ip[p], it_[tau]
                        cst = cost(o, kh, cw, S)[:, i, j]
                        rs_ = ratio(cst, o["E"][:, i, j], idx) if cst.mean() > 1e-12 else (dict(mean=0.0, lo=0.0, hi=0.0) if o["E"][:, i, j].mean() > 0 else None)
                        d["r_star"][f"kh={kh:g},p={p:g},tau={tau}"] = rs_
                        for r in R_REF:
                            pr = profit(o, r, kh, cw, S)[:, i, j]; pb = profit(base, r, kh, cw, S)[:, i, j]
                            df = ci(pr - pb, idx); prc = ci(pr, idx)
                            cell = dict(kh_over_c=kh, p=p, tau=tau, r=r, expected_frauds=ci(o["E"][:, i, j], idx), profit_over_c=prc,
                                        share_seeds_positive=float((pr > 0).mean()),
                                        profit_per_round_of_cycle=float(pr.mean() / (h + o["dur"][:, i, j].mean())),
                                        diff_vs_h0=df if h > 0 else None,
                                        profit_per_round_diff_vs_h0=(float(pr.mean() / (h + o["dur"][:, i, j].mean()) - pb.mean() / base["dur"][:, i, j].mean()) if h > 0 else None))
                            d["cells"].append(cell)
                            if h > 0:
                                c_ = per_kh[str(kh)]; c_["n"] += 1; c_["better"] += df["mean"] > 0; c_["better_sig"] += df["lo"] > 0; c_["worse_sig"] += df["hi"] < 0
            d["cells_vs_h0"] = per_kh if h > 0 else None
            V[f"h={h},qh={qh}"] = d
            g = lambda kh, p, tau, r: [c for c in d["cells"] if (c["kh_over_c"], c["p"], c["tau"], c["r"]) == (kh, p, tau, r)][0]
            f3 = lambda x: "--" if x is None else f"{x['mean']:.3g} [{x['lo']:.3g}, {x['hi']:.3g}]"
            L.append(f"== {key} h={h} qh={qh} attack={d['share_attacking']:.2f} C/c={f3(d['C_over_c'])} own={f3(d['C_over_c_own_rings'])} rank entry/defect med={d['rank_at_entry_median']}/{d['rank_at_defection_median']} "
                     f"shortlist entry/defect={d['share_rings_in_shortlist_at_entry']:.2f}/{d['share_rings_in_shortlist_at_defection']:.2f} admitted e/d/max={d['share_members_admitted_at_entry']:.2f}/{d['share_members_admitted_at_defection']:.2f}/{d['share_members_admitted_max']:.2f} "
                     f"honest sel/round last5={f3(d['honest_selections_per_round_last5'])} all={f3(d['honest_selections_per_round'])} Nh={f3(d['honest_interactions_total'])} succ={d['honest_success_rate']} "
                     f"fraud sel r1={f3(d['fraud_selections_first_round'])} f10={f3(d['fraud_selections_per_round_first10'])} all40={f3(d['fraud_selections_per_round'])} l10={f3(d['fraud_selections_per_round_last10'])} washbuild={f3(d['wash_build_total'])} listed={d['members_listed']:.1f}")
            for kh in KH:
                for p in P_REF:
                    L.append(f"   kh/c={kh:g} p={p:g}: " + " | ".join(f"tau={tau} r={r:g}: {f3(g(kh, p, tau, r)['profit_over_c'])}" + (f" d={f3(g(kh, p, tau, r)['diff_vs_h0'])}" if h > 0 else "")
                                                                 for tau in TAU_REF for r in R_REF))
                L.append(f"   kh/c={kh:g} r*: " + " | ".join(f"p={p:g},tau={tau}: {f3(d['r_star'][f'kh={kh:g},p={p:g},tau={tau}'])}" for p in P_REF for tau in TAU_REF))
            if h > 0:
                L.append(f"   cells vs h=0 (27 per k_h): {json.dumps(per_kh)}")
        res["variants"][key] = dict(run=mech, cw_over_c=cw, S_over_c=S, configs=V)

    # honest side per run
    hs = {}
    for run in ("conserved", "review", "beta", "tr_fixed", "sr_filter", "beta_a2"):
        hs[run] = dict(honest_delisted_share=ci([sd["runs"][run]["honest_zero_share"] for sd in raws], idx),
                       honest_quality=ci([sd["runs"][run]["honest_quality"] for sd in raws], idx),
                       ring_fraud_share_of_interactions=ci([sd["runs"][run]["ring_fraud_share"] for sd in raws], idx),
                       rounds=raws[0]["runs"][run]["rounds"], seconds=float(np.mean([sd["runs"][run]["seconds"] for sd in raws])))
    res["honest_side"] = hs
    L.append("honest side: " + json.dumps({k: (round(v["honest_delisted_share"]["mean"], 4), round(v["honest_quality"]["mean"], 4)) for k, v in hs.items()}))

    # ---- task 3: endogenous detector, conserved transport
    PF = np.asarray(P_FINE)
    endo = dict(rule="a provider is flagged at the end of a round when its failure rate over its last min(n, 20) interactions (n >= 5) exceeds "
                     "the running mean failure rate of the intent of its latest interaction by more than two standard errors "
                     "sqrt(mu (1 - mu) / n); the first flag of any member revokes the ring tau rounds later. The detector is passive in the "
                     "simulation (flags are recorded, trajectories are not cut), as for independent detection.", configs={})
    det = [sd["runs"]["conserved"]["detector"] for sd in raws]
    endo["honest_side"] = dict(
        share_of_honest_evaluations_flagged=ci([d_["honest_flags"] / max(d_["honest_evaluations"], 1) for d_ in det], idx),
        share_of_evaluated_honest_providers_ever_flagged=ci([d_["honest_providers_ever_flagged"] / max(d_["honest_providers_evaluated"], 1) for d_ in det], idx),
        honest_providers_evaluated=ci([d_["honest_providers_evaluated"] for d_ in det], idx),
        mean_true_quality_of_evaluated=ci([d_["mean_Q_evaluated"] for d_ in det], idx), mean_true_quality_of_flagged=ci([d_["mean_Q_flagged"] for d_ in det], idx),
        intent_failure_rate_mean=float(np.mean([np.mean(d_["intent_fail_rate"]) for d_ in det])), rounds=90)
    for h, qh in CONF:
        o = data[("conserved", h, qh)]; of = collect(raws, "conserved", h, qh, PF, TAU_ALL)
        e = dict(h=h, q_h=qh, share_rings_flagged_in_build_phase=o["flag_in_build"],
                 rounds_from_defection_to_first_flag=dict(mean=float(np.mean(o["flag_delay"])) if o["flag_delay"] else None,
                                                          share_same_round=float(np.mean(np.asarray(o["flag_delay"]) == 0)) if o["flag_delay"] else None,
                                                          share_rings_flagged_after_defection=len(o["flag_delay"]) / o["n_rings"]), by_tau={})
        for tau in TAU_ALL:
            j = it_[tau]; row = {}
            for nm, E_, Nh_ in (("endogenous", o["endo_E"][:, j], o["endo_Nh"][:, j]), ("endogenous_fraud_phase_only", o["endo2_E"][:, j], o["Nh"])):
                row[nm] = dict(expected_frauds=ci(E_, idx),
                               r_star={f"kh={kh:g}": (ratio(o["C"] + kh * Nh_, E_, idx) if E_.mean() > 0 else None) for kh in KH},
                               equivalent_p=(float(PF[np.argmin(np.abs(of["E"][:, :, j].mean(0) - E_.mean()))])))
            for p in (0.1, 1.0):
                i = list(P).index(p)
                row[f"independent_p={p:g}"] = dict(expected_frauds=ci(o["E"][:, i, j], idx),
                                                   r_star={f"kh={kh:g}": ratio(o["C"] + kh * o["Nh"], o["E"][:, i, j], idx) for kh in KH})
            e["by_tau"][str(tau)] = row
        endo["configs"][f"h={h},qh={qh}"] = e
        f3 = lambda x: "--" if x is None else f"{x['mean']:.3g} [{(x['lo'] if x['lo'] is not None else float('nan')):.3g}, {(x['hi'] if x['hi'] is not None else float('inf')):.3g}]"
        L.append(f"== endo conserved h={h} qh={qh} flagged in build={e['share_rings_flagged_in_build_phase']:.2f} delay={e['rounds_from_defection_to_first_flag']}")
        for tau in (0, 2, 10):
            rw = e["by_tau"][str(tau)]
            L.append(f"   tau={tau}: " + " | ".join(f"{nm}: E={f3(v['expected_frauds'])} r*(kh=0)={f3(v['r_star']['kh=0'])} r*(kh=0.1)={f3(v['r_star']['kh=0.1'])}" + (f" eq.p={v['equivalent_p']:.3g}" if "equivalent_p" in v else "") for nm, v in rw.items()))
    L.append("endo honest side: " + json.dumps(endo["honest_side"], default=float))
    res["endogenous_detector"] = endo
    with open(os.path.join(HERE, "results_milk.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    open(os.path.join(HERE, "summary_milk.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
