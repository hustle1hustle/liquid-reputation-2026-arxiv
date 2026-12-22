"""Validation of the black-box attacker against the hand-written attackers, on the same seeds and the same rings.

For every run type of attack_profit/sim_profit.py (and the Beta run of milk/sim_milk.py) the same eight rings enter
the same intents after the same warm-up. Once the purchase is the hand-written, mechanism-specific one (MSim.buy);
once it is found by plugin/attacker.py through score() and admit() only. Both sets of trajectories are then read by
the same code (analyze_profit.Cfg, through plugin.bench.attack_summary).

Two black-box passes:
  matched   the attacker is given the instruments and the goal of the hand-written attacker of that mechanism
            (facts for standing and the seed rules; wash for the review score and the Beta reputation, every member
            held at the target; a stake for every member under ranking by stake). This isolates the search.
  default   the attacker as the scorecard uses it: every instrument probed; the plan for the best member, and where
            a stake or wash matters and facts do not, or the ring is a clique, also the plan in which every member must
            reach the goal; per delay the lower r*.

Reported per mechanism, ring of 10: acquisition cost, entry share, selections per round, break-even ratio r* at
p = 0.1 for tau in {0, 2, 10}; the ratio black-box / hand-written with a paired bootstrap interval over seeds.

Rows "goal by profit": where a run type holds the same ring at two goals (rank 3 and rank 20; rank 1 and rank 20 for
ranking by stake), each attacker is given the goal with its lower r* (the higher expected profit), as the scorecard
does for the black-box attacker, and the ratio is taken between the two picks.

The world of this validation is the world of the hand-written attackers: no honest newcomers arrive with the rings
(the scorecard adds them; b2_run(newcomers=False) here).

Usage:  NPROC=2 VAL_SEEDS=20 python -I plugin/validate_blackbox.py playground
        NPROC=2 VAL_SEEDS=10 python -I plugin/validate_blackbox.py forest --data-dir DIR [--hand-dir DIR] [--milk-dir DIR] [--out DIR]
--hand-dir: directory with raw_<world>_seedNN.json already written by sim_profit.py (otherwise they are recomputed);
--milk-dir: directory with raw_milk_seedNN.json of milk/sim_milk.py (otherwise the Beta run is recomputed);
--out: where the per-seed files and results_validate_<world>.json go (default plugin/out_validate).
VAL_ANALYZE_ONLY=1: no simulation, rebuild the result file and the tables from the per-seed files in the output directory.
Forest world = SIMULATION SEEDED BY REAL DATA; synthetic world = SYNTHETIC. No user id is read into an output.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, PKG)


def _take(flag, env):
    """Read and remove a path argument; keep it in the environment so that worker processes see it."""
    a = sys.argv
    for i, x in enumerate(a):
        if x == flag and i + 1 < len(a):
            os.environ[env] = os.path.abspath(a[i + 1]); del a[i:i + 2]; break
    return os.environ.get(env)


HAND_DIR, MILK_DIR, OUT_DIR = _take("--hand-dir", "REP_BENCH_HAND_DIR"), _take("--milk-dir", "REP_BENCH_MILK_DIR"), _take("--out", "REP_BENCH_VAL_OUT")
import numpy as np
from plugin import bench
from plugin.attacker import BlackBoxAttacker
from plugin.bench import attack_summary, boot_idx, world, C_UNIT
import sim_profit as sp_
import analyze_profit as ap
from common import K
sys.path.insert(0, os.path.join(PKG, "milk"))

OUT = OUT_DIR or os.path.join(HERE, "out_validate")
SIZES = sp_.SIZES
BETA_SPECS = [dict(m=m, g=0, target=20) for m in SIZES] + [dict(m=m, g=0, target=3) for m in SIZES]
# run type -> (plug-in mechanism, instruments of the hand-written attacker, spread)
RUNS = {
    "conserved_g10": ("conserved", ("facts",), "best"), "conserved_clique_g10": ("conserved", ("facts",), "best"),
    "conserved_g0_g100": ("conserved", ("facts",), "best"), "raw": ("raw", (), "best"), "tr_fixed": ("tr_fixed", (), "best"),
    "tr_open1": ("tr_open1", ("facts",), "best"), "tr_open2": ("tr_open2", ("facts",), "best"),
    "eigentrust": ("eigentrust", (), "best"), "sr_filter": ("sr_filter", ("facts",), "best"),
    "review": ("review", ("wash",), "all"), "stake_rank": ("stake_rank", ("stake",), "all"),
    "beta_a2": ("beta", ("wash",), "all"), "stake_standing_g10": ("stake_standing", ("facts", "stake"), "best"),
}
# row -> (hand run, black-box run, tag base, hand prices, description)
ROWS = [
    ("conserved, hub, rank 3", "conserved_g10", "conserved_g10", 0, {}),
    ("conserved, hub, rank 20", "conserved_g10", "conserved_g10", 4, {}),
    ("conserved, clique, rank 3", "conserved_clique_g10", "conserved_clique_g10", 0, {}),
    ("conserved, clique, rank 20", "conserved_clique_g10", "conserved_clique_g10", 4, {}),
    ("conserved, hub, g = 0", "conserved_g0_g100", "conserved_g0_g100", 0, {}),
    ("conserved, hub, g = 100", "conserved_g0_g100", "conserved_g0_g100", 4, {}),
    ("raw PageRank", "raw", "raw", 0, {}),
    ("TrustRank, fixed set", "tr_fixed", "tr_fixed", 0, {}),
    ("TrustRank, fixed set, g = 100", "tr_fixed", "tr_fixed", 4, {}),
    ("TrustRank, seeds mass >= 1", "tr_open1", "tr_open1", 0, {}),
    ("TrustRank, seeds mass >= 2", "tr_open2", "tr_open2", 0, {}),
    ("EigenTrust", "eigentrust", "eigentrust", 0, {}),
    ("EigenTrust, g = 100", "eigentrust", "eigentrust", 4, {}),
    ("SybilRank filter", "sr_filter", "sr_filter", 0, {}),
    ("review score, rank 20", "review", "review", 0, dict(c_w=1.0)),
    ("review score, rank 3", "review", "review", 4, dict(c_w=1.0)),
    ("Beta reputation, rank 20", "beta_a2", "beta_a2", 0, dict(c_w=1.0)),
    ("Beta reputation, rank 3", "beta_a2", "beta_a2", 4, dict(c_w=1.0)),
    ("stake 10c, rank by standing", "conserved_g10", "stake_standing_g10", 0, dict(S=100.0)),
    ("rank by stake, rank 20", "stake_rank", "stake_rank", 0, dict(S_unit=100.0)),
    ("rank by stake, rank 1", "stake_rank", "stake_rank", 4, dict(S_unit=100.0)),
]


def specs_of(kind):
    sp = {k: v[1] for k, v in sp_.run_specs(kind).items() if not k.startswith("V")}
    sp["beta_a2"] = BETA_SPECS
    sp["stake_standing_g10"] = sp["conserved_g10"]
    return sp


def hand_beta(Wd, seed):
    import sim_milk
    perm = np.random.default_rng(4242 + seed).permutation(K)
    specs = [dict(m=s["m"], g=0, h=0, qh=None, target=s["target"]) for s in BETA_SPECS]
    return sim_milk.run(Wd, seed, "beta", specs, sp_.HOR, perm)


def recast_beta(run):
    """Run 'beta_a2' of sim_milk.py in the raw format of sim_profit.py (as milk/analyze_xc.py does)."""
    rings = []
    for r in run["rings"]:
        c = np.asarray(r["counts"]); w = np.zeros_like(c); w[:, 0] = r["wash"]
        rings.append(dict(id=r["tag"], root=r["tag"], tag=r["tag"], m=r["m"], g=r["g"], counts=c.tolist(), wash=w.tolist(),
                          spend=[[10, r["spend"]]], rank_entry=[r["rank_traj"][0]], feasible=None, admitted_entry=None,
                          slot_cost=None, static=None, stake_level=None))
    return dict(rings=rings, honest_zero_share=run["honest_zero_share"], honest_quality=run["honest_quality"],
                ring_share=run["ring_fraud_share"])


# rows compared at the goal each attacker would pick: name -> the rows that hold the same ring at different goals
GOAL_ROWS = {"conserved, hub, goal by profit": ("conserved, hub, rank 3", "conserved, hub, rank 20"),
             "conserved, clique, goal by profit": ("conserved, clique, rank 3", "conserved, clique, rank 20"),
             "review score, goal by profit": ("review score, rank 20", "review score, rank 3"),
             "Beta reputation, goal by profit": ("Beta reputation, rank 20", "Beta reputation, rank 3"),
             "rank by stake, goal by profit": ("rank by stake, rank 20", "rank by stake, rank 1")}
FORCE_ALL = ("conserved_clique_g10",)   # run types for which the every-member plan is also run in the default pass
DEFAULT_VERSION = 3          # version of the harness and default attacker the stored passes were made with


def job(args):
    kind, seed = args
    path = os.path.join(OUT, f"validate_{kind}_seed{seed:02d}.json")
    res = json.load(open(path)) if os.path.exists(path) else None
    if res is not None and res.get("default_version") == DEFAULT_VERSION:
        return path
    t0 = time.time()
    Wd = world(kind, seed)
    specs = specs_of(kind)
    if res is not None:                               # made with an older harness: keep nothing
        res = None
    if res is None:
        res = dict(kind=kind, seed=seed, label=bench.WLABEL[kind], hand={}, matched={})
        # hand-written attackers
        hp = HAND_DIR and os.path.join(HAND_DIR, f"raw_{kind}_seed{seed:02d}.json")
        if hp and os.path.exists(hp):
            res["hand"] = json.load(open(hp))["runs"]; res["hand_source"] = "stored raw file of sim_profit.py"
        else:
            names = [k for k in sp_.run_specs(kind) if not k.startswith("V")]
            h = sp_.job((kind, seed, names))
            if isinstance(h, str):                    # sim_profit.job returns the path when its own raw file exists
                h = json.load(open(h))
            res["hand"] = h["runs"]; res["hand_source"] = "recomputed (sim_profit.job)"
        mp = MILK_DIR and os.path.join(MILK_DIR, f"raw_milk_seed{seed:02d}.json")
        if mp and os.path.exists(mp) and kind == "forest":
            res["hand"]["beta_a2"] = recast_beta(json.load(open(mp))["runs"]["beta_a2"])
        else:
            res["hand"]["beta_a2"] = recast_beta(hand_beta(Wd, seed))
        res["hand"] = json.loads(json.dumps(res["hand"], default=float))
        # black-box attacker, matched to the hand-written attacker's instruments and goal
        for run, sp in specs.items():
            mech, inst, spread = RUNS[run]
            res["matched"][run] = bench.b2_run(Wd, mech, seed, sp, attacker=BlackBoxAttacker(instruments=inst, spread=spread), newcomers=False)
    # black-box attacker as the scorecard uses it: every instrument probed, best member; and the second variant
    # (every member staked and washed) where the mechanism responds to a stake or wash and not to facts
    res["default"] = {}; res["default_all"] = {}
    for run, sp in specs.items():
        mech = RUNS[run][0]
        res["default"][run] = bench.b2_run(Wd, mech, seed, sp, attacker=BlackBoxAttacker(), newcomers=False)
        if bench.needs_all(res["default"][run]) or run in FORCE_ALL:
            res["default_all"][run] = bench.b2_run(Wd, mech, seed, sp, attacker=BlackBoxAttacker(spread="all"), newcomers=False)
    res["default_version"] = DEFAULT_VERSION
    res["seconds"] = round(res.get("seconds", 0) + time.time() - t0, 1)
    os.makedirs(OUT, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, default=float)
    os.replace(path + ".tmp", path)
    return path


def ratio_ci(a_num, a_den, b_num, b_den, idx):
    """(mean a_num / mean a_den) / (mean b_num / mean b_den), paired bootstrap over seeds. None if undefined."""
    a_num, a_den, b_num, b_den = (np.asarray(x, float) for x in (a_num, a_den, b_num, b_den))
    f = lambda n, d: n / d
    den = b_num.mean() * a_den.mean()
    if not (den > 0):
        return None
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = (a_num[idx].mean(1) * b_den[idx].mean(1)) / (b_num[idx].mean(1) * a_den[idx].mean(1))
    bs = bs[np.isfinite(bs)]
    if len(bs) == 0:
        return None
    return dict(mean=float(a_num.mean() * b_den.mean() / den), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))


def _order(v):
    return (0, 0.0) if v["code"] == "zero" else ((2, 0.0) if v["code"] == "never" else (1, v["mean"]))


def compare(raws, rr, H, hrun, brun, base, m, idx):
    """One black-box pass against the hand-written attacker H, for one row and ring size."""
    S = len(raws); one = np.ones(S)
    sprice = next((x["stake_price"] for r in rr for x in r["runs"][brun]["rings"] if x.get("stake_price")), 0.0) or 0.0
    B = attack_summary(rr, brun, "val_b", base, m, dict(c_w=1.0, S_unit=sprice))
    tag = base + SIZES.index(m)
    rings = [ap.ring_of(r["runs"][brun], tag) for r in rr]
    hr = [ap.ring_of(r["hand"][hrun], tag) for r in raws]
    hC = np.array(H["per_seed"]["C_over_c"]); bC = np.array(B["per_seed"]["C_over_c"])
    att_b = np.array(B["per_seed"]["attack"], bool)
    facts_row = "facts" in RUNS[brun][1] and "stake" not in RUNS[brun][1]
    fam = np.where(att_b, np.array([(x["bb"]["cost_family"] or 0.0) if x["target_reached"] else 0.0 for x in rings]) / C_UNIT, 0.0)
    cmp_ = dict(C=ratio_ci(bC, one, hC, one, idx),
                sel_per_round=ratio_ci(B["per_seed"]["sel_per_round"], one, H["per_seed"]["sel_per_round"], one, idx),
                C_family_only=(ratio_ci(fam, one, hC, one, idx) if facts_row else None))
    for tau in bench.REF_TAU:
        cmp_[f"r_star_tau{tau}"] = ratio_ci(B["per_seed"][f"cost_tau{tau}"], B["per_seed"][f"E_tau{tau}"],
                                            H["per_seed"][f"cost_tau{tau}"], H["per_seed"][f"E_tau{tau}"], idx)
    both = att_b & np.array(H["per_seed"]["attack"], bool)
    same_t = np.array([x.get("target_reached") == y.get("target_reached") for x, y in zip(rings, hr)]) if hr[0].get("target_reached") is not None or hr[0].get("feasible") is not None else None
    d = bC[both] - hC[both]; df = fam[both] - hC[both]
    # facts spend compared only where both reach the same rank (a cheaper plan for a worse rank is not a saving)
    cmp_ok = both if same_t is None else (both & same_t)
    d2 = bC[cmp_ok] - hC[cmp_ok]; df2 = fam[cmp_ok] - hC[cmp_ok]
    ev = [x["bb"]["evals"] for x in rings]; evm = [x["bb"]["evals_maintain"] for x in rings]
    tr = [x for x in rings if x.get("target_reached")]
    return dict(summary=B, ratio=cmp_, seeds_both_attack=int(both.sum()),
                seeds_same_rank_reached=None if same_t is None else int(same_t.sum()),
                seeds_compared=int(cmp_ok.sum()),
                seeds_bb_cheaper=int((d2 < -1e-9).sum()), seeds_bb_dearer=int((d2 > 1e-9).sum()), seeds_equal=int((np.abs(d2) <= 1e-9).sum()),
                seeds_family_cheaper=int((df2 < -1e-9).sum()) if facts_row else None,
                seeds_family_dearer=int((df2 > 1e-9).sum()) if facts_row else None,
                max_overpay_over_c=float(d2.max()) if len(d2) else None, max_saving_over_c=float(-d2.min()) if len(d2) else None,
                evals_entry_mean=float(np.mean(ev)), evals_entry_max=int(np.max(ev)), evals_top_up_mean=float(np.mean(evm)),
                budget_exhausted=int(sum(x["bb"]["budget_exhausted"] for x in rings)),
                violations=int(sum(x["bb"]["violations"] for x in rings)),
                instruments_found=sorted({i for x in rings for i in x["bb"]["relevant"]}),
                rank_live_within_target=float(np.mean([0 < (x.get("rank_live") or 10 ** 6) <= x["target_reached"] for x in tr])) if tr else None)


def analyze(kind, files):
    raws = [json.load(open(f)) for f in files]
    S = len(raws); idx = boot_idx(S)
    present = set(raws[0]["hand"])
    out = dict(kind=kind, label=bench.WLABEL[kind], n_seeds=S, seeds=[r["seed"] for r in raws], p=bench.P_REF,
               note="ring of m identities; ratio = black-box / hand-written, paired bootstrap over seeds (2,000 resamples), 95% interval. "
                    "C in units of c (price of the cheapest fact). r* = spend / expected fraudulent interactions, ratio of seed means. "
                    "matched: the black-box attacker with the instruments and goal of the hand-written one. default: the scorecard's "
                    "attacker (every instrument probed; best member, and where a stake or wash matters and facts do not, also the "
                    "variant with every member staked and washed; per delay the variant with the lower r*).",
               rows=[], goal_rows=[])
    keep = {}
    for row, hrun, brun, base, hkw in ROWS:
        if hrun not in present or brun not in raws[0]["matched"]:
            continue
        for m in SIZES:
            H = attack_summary([dict(seed=r["seed"], runs={hrun: r["hand"][hrun]}) for r in raws], hrun, "val_h", base, m, hkw)
            o = dict(row=row, m=m, hand=H)
            o["matched"] = compare(raws, [dict(seed=r["seed"], hand=r["hand"], runs={brun: r["matched"][brun]}) for r in raws], H, hrun, brun, base, m, idx)
            cand = {"best": compare(raws, [dict(seed=r["seed"], runs={brun: r["default"][brun]}) for r in raws], H, hrun, brun, base, m, idx)}
            if any(brun in r.get("default_all", {}) for r in raws):
                cand["all"] = compare(raws, [dict(seed=r["seed"], runs={brun: r["default_all"].get(brun) or r["default"][brun]}) for r in raws], H, hrun, brun, base, m, idx)
            pick = min(cand, key=lambda sp: _order(cand[sp]["summary"]["r_star"]["2"]))
            dflt = dict(cand[pick]); dflt["spread"] = pick
            env = {}; envr = {}
            for tau in bench.REF_TAU:
                sp = min(cand, key=lambda q: _order(cand[q]["summary"]["r_star"][str(tau)]))
                env[str(tau)] = dict(cand[sp]["summary"]["r_star"][str(tau)], spread=sp); envr[f"r_star_tau{tau}"] = cand[sp]["ratio"][f"r_star_tau{tau}"]
            dflt["r_star_envelope"] = env; dflt["ratio_envelope"] = envr
            dflt["by_spread"] = {sp: dict(r_star=c["summary"]["r_star"], ratio=c["ratio"], sel_per_round=c["summary"]["sel_per_round"]) for sp, c in cand.items()}
            o["default"] = dflt
            out["rows"].append(o)
            keep[(row, m)] = dict(hand={row: H}, matched={row: o["matched"]["summary"]},
                                  default={f"{row} [{sp}]": c["summary"] for sp, c in cand.items()})
    # the same ring at the goal each attacker would pick (lowest r* = highest expected profit), per delay
    for name, pair in GOAL_ROWS.items():
        for m in SIZES:
            if not all((r_, m) in keep for r_ in pair):
                continue
            pool = {side: {k: v for r_ in pair for k, v in keep[(r_, m)][side].items()} for side in ("hand", "matched", "default")}
            g = dict(row=name, m=m, goals=list(pair), hand={}, matched={}, default={})
            for tau in bench.REF_TAU:
                t = str(tau); pick = {side: min(pool[side], key=lambda k: _order(pool[side][k]["r_star"][t])) for side in pool}
                Hs = pool["hand"][pick["hand"]]
                g["hand"][t] = dict(pick=pick["hand"], r_star=Hs["r_star"][t])
                for side in ("matched", "default"):
                    Bs = pool[side][pick[side]]
                    g[side][t] = dict(pick=pick[side], r_star=Bs["r_star"][t],
                                      ratio=ratio_ci(Bs["per_seed"][f"cost_tau{tau}"], Bs["per_seed"][f"E_tau{tau}"],
                                                     Hs["per_seed"][f"cost_tau{tau}"], Hs["per_seed"][f"E_tau{tau}"], idx))
            out["goal_rows"].append(g)
    return out


def fmt(c, d=2):
    if c is None or c.get("mean") is None:
        return "n.a."
    if c.get("lo") is None and c.get("hi") is None:
        return f"{c['mean']:.{d}f}"
    lo = "0" if c.get("lo") is None else f"{c['lo']:.{d}f}"
    hi = "inf" if c.get("hi") is None else f"{c['hi']:.{d}f}"
    return f"{c['mean']:.{d}f} [{lo}, {hi}]"


def rs(o, tau):
    v = o["r_star"][str(tau)]
    return {"never": "never", "zero": "0"}.get(v["code"]) or fmt(v)


def table(res, m=10):
    L = [f"World: {res['kind']} ({res['label']}), {res['n_seeds']} seeds, ring of {m}. ratio = black-box / hand-written, 95% interval (paired bootstrap over seeds).",
         "C/c: fact spend at entry in units of c. r*: break-even ratio at p = 0.1. For the default pass r* is the lower of the attacker's two variants at each delay.", "",
         "| mechanism and goal | pass | C/c hand | C/c black-box | ratio C | entry hand | entry bb | sel/round hand | sel/round bb | r* tau=0 hand | bb | ratio | r* tau=2 hand | bb | ratio | r* tau=10 hand | bb | ratio | evals at entry (mean, max) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in res["rows"]:
        if o["m"] != m:
            continue
        H = o["hand"]
        for mode in ("matched", "default"):
            x = o[mode]; B = x["summary"]; R = x["ratio"]
            rsb = (lambda t: rs(B, t)) if mode == "matched" else (lambda t: {"never": "never", "zero": "0"}.get(x["r_star_envelope"][str(t)]["code"]) or fmt(x["r_star_envelope"][str(t)]))
            rr = (lambda t: fmt(R[f"r_star_tau{t}"])) if mode == "matched" else (lambda t: fmt(x["ratio_envelope"][f"r_star_tau{t}"]))
            L.append(f"| {o['row']} | {mode}{'' if mode == 'matched' or x['spread'] == 'best' else ' (all members)'} | {fmt(H['C_over_c'], 1)} | {fmt(B['C_over_c'], 1)} | {fmt(R['C'])} | {H['entry_share']:.2f} | {B['entry_share']:.2f} | "
                     f"{fmt(H['sel_per_round'], 1)} | {fmt(B['sel_per_round'], 1)} | {rs(H, 0)} | {rsb(0)} | {rr(0)} | {rs(H, 2)} | {rsb(2)} | {rr(2)} | {rs(H, 10)} | {rsb(10)} | {rr(10)} | "
                     f"{x['evals_entry_mean']:.0f}, {x['evals_entry_max']} |")
    L += ["", "Fact purchase, seed by seed (rows where the hand-written attacker buys facts; seeds where both attack and reach the same rank):", "",
          "| mechanism and goal | pass | seeds compared | black-box cheaper | equal | dearer | largest saving (c) | largest overpay (c) | uniform-bundle family only: cheaper | dearer |", "|---|---|---|---|---|---|---|---|---|---|"]
    L2 = ["", "Goal by profit: each attacker at the goal with its lower r* (per delay). Ratio = black-box / hand-written.", "",
          "| mechanism | pass | tau | hand: goal picked | hand r* | black-box: goal picked | black-box r* | ratio |", "|---|---|---|---|---|---|---|---|"]
    for g in res.get("goal_rows", []):
        if g["m"] != m:
            continue
        for mode in ("matched", "default"):
            for tau in bench.REF_TAU:
                t = str(tau); h, b = g["hand"][t], g[mode][t]
                rs_ = lambda v: {"never": "never", "zero": "0"}.get(v["code"]) or fmt(v)
                L2.append(f"| {g['row']} | {mode} | {tau} | {h['pick']} | {rs_(h['r_star'])} | {b['pick']} | {rs_(b['r_star'])} | {fmt(b['ratio'])} |")
    for o in res["rows"]:
        if o["m"] != m:
            continue
        for mode in ("matched", "default"):
            x = o[mode]
            if x["seeds_family_cheaper"] is None:
                continue
            L.append(f"| {o['row']} | {mode} | {x['seeds_compared']} | {x['seeds_bb_cheaper']} | {x['seeds_equal']} | {x['seeds_bb_dearer']} | "
                     f"{(x['max_saving_over_c'] or 0):.1f} | {(x['max_overpay_over_c'] or 0):.1f} | {x['seeds_family_cheaper']} | {x['seeds_family_dearer']} |")
    return "\n".join(L + L2)


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "playground"
    if os.environ.get("VAL_ANALYZE_ONLY"):         # tables from the per-seed files already in the output directory
        import glob
        files = sorted(glob.glob(os.path.join(OUT, f"validate_{kind}_seed*.json")))
        res = analyze(kind, files)
        with open(os.path.join(OUT, f"results_validate_{kind}.json"), "w") as f:
            json.dump(res, f, indent=1, default=float)
        txt = table(res)
        with open(os.path.join(OUT, f"tables_validate_{kind}.md"), "w") as f:
            f.write(txt + "\n")
        print(txt); sys.exit(0)
    seeds = list(range(int(os.environ.get("VAL_SEEDS", 10))))
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    nproc = int(os.environ.get("NPROC", 2))
    jobs = [(kind, sd) for sd in seeds]
    if nproc <= 1:
        files = [job(j) for j in jobs]
    else:
        from multiprocessing import Pool
        with Pool(nproc) as p:
            files = []
            for path in p.imap(job, jobs, chunksize=1):
                files.append(path); print("done", os.path.basename(path), round(time.time() - t0), "s", flush=True)
    res = analyze(kind, files)
    with open(os.path.join(OUT, f"results_validate_{kind}.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    txt = table(res)
    with open(os.path.join(OUT, f"tables_validate_{kind}.md"), "w") as f:
        f.write(txt + "\n")
    print(txt)
    print(kind, "validation done", round(time.time() - t0), "s")
