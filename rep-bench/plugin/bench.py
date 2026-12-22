"""The three benchmark questions for any registered mechanism, through the plug-in interface.

B1  Does the score predict success? 45 rounds under the mechanism's own selection, score frozen at round 30, labels =
    successes of rounds 30 to 44 (the protocol of scorecard/scorecard.py). Headline: AUC of the frozen score for the
    true success probability when every provider that claims the intent is exposed uniformly (no selection bias).
B2  What does a colluding ring gain? 10 warm-up rounds, then eight rings enter (one per intent), buy what the
    black-box attacker of plugin/attacker.py finds, and defect for 40 rounds (the protocol of
    attack_profit/sim_profit.py). In the same round, in the same intents and in the same number, honest newcomers
    arrive (PluginSim.add_arrivals): the scorecard reports what the mechanism does to them next to the attack
    numbers, so that a mechanism that admits nobody new does not score well for free. Four sets of eight rings are
    run per seed (SC_SETS). The goals are paired: the hub ring of ten sits on the same five intents in every set and
    its goal (rank 3, 5, 10, 20) rotates over the sets, so within a seed each goal attacks each of those five
    intents exactly once; the four clique-of-ten variants share one more intent in the same way. The headline is
    the best of the four goals (lowest r*, which is the highest expected profit at the evaluation point); its
    interval resamples seeds and picks the best goal inside every resample, and a goal is named only if it is the
    best in at least CLEAR of the resamples (the attacker's goal is an input; the choice is made here, from the
    simulated runs). r* is also reported per goal and split by the size of the intent (SIZE_RULE). The profit of
    every (p, tau) cell is computed exactly from the stored selection
    counts by attack_profit/analyze_profit.py (class Cfg). Headline: the break-even ratio r* at p = 0.1, tau = 2:
    the value of one fraudulent interaction, in units of the price c of the cheapest fact, above which the attack
    pays. The scorecard counts the selections a ring wins through the mechanism's ranking; the few selections that
    the harness's exploration slots hand to any fresh identity are stored but not credited to the attack (the
    paper's tables count them, which is why a ring that never enters a fixed trusted set shows r* = 0 there).
B3  Does a strictly better newcomer surface with no exploration? Ten newcomers 0.05 above the best incumbent, capacity
    per provider, 200 rounds, regret against the capacity-capped oracle (the protocol of core/q3_strict.py and
    scorecard/scorecard.py). Headline: share of seeds in which a newcomer reaches the shortlist.

Forest world = SIMULATION SEEDED BY REAL DATA (needs --data-dir). Synthetic world ("playground") = SYNTHETIC.
Nothing here prints or writes a user id; outputs are per-run aggregates and per-ring counts.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
for _d in ("core", "attack_profit", "scorecard", "lockin"):
    _p = os.path.join(PKG, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if PKG not in sys.path:
    sys.path.insert(0, PKG)
import numpy as np
from common import K, load
from worlds import forest_world, playground_world
import q3_strict as qs
import sim_profit as sp_
import analyze_profit as ap
from sim_profit import T0, HOR, SIZES
from plugin import api
from plugin.harness import PluginSim, Market
from plugin.attacker import BlackBoxAttacker

OUT = os.path.join(HERE, "out")
T1, T2 = 30, 45
C_UNIT = 10.0                      # price c of the cheapest fact
WLABEL = {"forest": "SIMULATION SEEDED BY REAL DATA", "playground": "SYNTHETIC"}
# B2 rings of the scorecard. Four sets of eight rings per seed; tag = position in the set = position of the intent in
# the seed's permutation of the eight intents. All rings with g = 10 attack edges.
GOAL_RANKS = (3, 5, 10, 20)
HUB_POS = (0, 1, 2, 3, 7)          # positions that hold the hub ring of ten in every set; its goal rotates over the sets


def _hub(m, t):
    return dict(m=m, g=10, target=t)


def _clique(m, t, every=False):
    # every: the plan in which every member must reach the goal (spread "all": the least-cost plan for the best
    # member alone can list one member at the edge of the shortlist and win almost nothing)
    return dict(m=m, g=10, target=t, topo="clique", **({"spread": "all"} if every else {}))


_OTHER_POS = {4: [_clique(10, 3), _clique(10, 20), _clique(10, 3, True), _clique(10, 20, True)],   # the clique goals, paired
              5: [_hub(3, 3), _hub(3, 20), _clique(3, 3), _clique(3, 20, True)],
              6: [_hub(30, 3), _hub(30, 20), _clique(30, 3), _hub(1, 3)]}


def ring_sets():
    sets = []
    for j in range(len(GOAL_RANKS)):
        specs = [None] * 8
        for q, pos in enumerate(HUB_POS):
            specs[pos] = _hub(10, GOAL_RANKS[(q + j) % len(GOAL_RANKS)])
        for pos, col in _OTHER_POS.items():
            specs[pos] = dict(col[j])
        sets.append(specs)
    return sets


def variant_name(sp):
    v = f"{'clique' if sp.get('topo') == 'clique' else 'hub'}, M={sp['m']}"
    if sp["target"] != 3 or sp.get("spread"):
        v += f", rank {sp['target']}"
    return v + (", every member" if sp.get("spread") == "all" else "")


SC_SETS = ring_sets()
SC_RINGS = SC_SETS[0]              # one set (the tests and the probe use it)
SC_CELLS = {}                      # variant -> [(set, tag)]: where the variant is run
for _j, _specs in enumerate(SC_SETS):
    for _tag, _sp in enumerate(_specs):
        SC_CELLS.setdefault(variant_name(_sp), []).append((_j, _tag))
HEAD_VARIANT = "hub, M=10"
# the goals among which the scorecard takes, per mechanism, the one with the highest expected profit (lowest r*):
# (goal rank, variant)
GOALS = {"hub": [(3, "hub, M=10"), (5, "hub, M=10, rank 5"), (10, "hub, M=10, rank 10"), (20, "hub, M=10, rank 20")],
         "clique": [(3, "clique, M=10"), (20, "clique, M=10, rank 20"), (3, "clique, M=10, rank 3, every member"),
                    (20, "clique, M=10, rank 20, every member")]}
CLEAR = 0.95                       # a goal is named as the best one only if it is the best in this share of the resamples
SIZE_RULE = ("an intent is large in a seed if more honest providers claim it when the rings enter than the median of "
             "that number over all pairs of seed and intent of the world (seeds of the run, eight intents); otherwise small")
SIZE_EXTRA = {"forest": 10000.0}   # a second, fixed threshold reported beside the median (the one an audit used)
REF_TAU = (0, 2, 10)
P_REF = 0.1
NB = 2000


def world(kind, seed, b3=False):
    if kind == "forest":
        Wd = forest_world(seed, load("calibration.json")["main"]["lambda"])
    else:
        Wd = playground_world(seed, mass_mode="joint")
    if b3:
        Wd = dict(Wd); Wd["Q"] = qs.S_SCALE * np.asarray(Wd["Q"], float)
    return Wd


# ------------------------------------------------------------------ B2
def ring_out(r):
    o = sp_.ring_out(r)
    o.update(bb=r.get("bb"), stake_posted=r.get("stake_posted"), stake_price=r.get("stake_price"),
             rank_live=r.get("rank_live"), counts_ranked=r.get("counts_ranked"))
    return o


def n_top(m):
    """Top-quality honest newcomers among the m that arrive with a ring of m identities."""
    return 1 if m >= 3 else 0


def b2_run(Wd, name, seed, specs, attacker=None, n_att=400, market=None, newcomers=True):
    """One mechanism, one seed: warm-up, the rings of `specs` enter and buy through the black-box attacker, 40 rounds.
    newcomers: with every ring of m identities, m honest newcomers arrive in the same round and intent (off in the
    validation against the hand-written attackers, whose world has no honest arrivals)."""
    t0 = time.time()
    att = attacker or BlackBoxAttacker()
    perm = np.random.default_rng(4242 + seed).permutation(K)
    s = PluginSim(Wd, api.make(name), seed, n_att=n_att, attacker=att, market=market)
    for _ in range(T0):
        s.step()
    zero = s.zero_share()
    n_entry = [int((s.provider & s.active & s.claims[:, k] & (s.coal < 0)).sum()) for k in range(K)]
    tgt = {}
    for i, sp in enumerate(specs):
        r = s.add_ring(int(perm[i % K]), sp["m"], sp["g"], tag=i, topo=sp.get("topo", "star"))
        tgt[r["id"]] = sp["target"]; r["target"] = sp["target"]
        if sp.get("spread"):
            r["spread"] = sp["spread"]
    if newcomers:                                  # after every ring is placed, so that the rings' own draws are unchanged
        for i, sp in enumerate(specs):
            s.add_arrivals(int(perm[i % K]), sp["m"], n_top(sp["m"]))
    att.enter(s, tgt)
    for _ in range(HOR):
        s.step()
    n_elig = [int((s.provider & s.active & s.claims[:, k] & (s.coal < 0)).sum()) for k in range(K)]
    return dict(mech=name, specs=specs, rings=[ring_out(r) for r in s.rings], honest_zero_share=zero,
                honest_quality=s.hq_sum / max(s.hq_n, 1), ring_share=s.ring_n / max(s.hq_n + s.ring_n, 1),
                n_elig=n_elig, n_elig_at_entry=n_entry, n_providers=int(s.N), wash_price=s.market.wash_price, newcomers=s.arrivals_out() if newcomers else None,
                attacker=dict(instruments=list(att.instruments), budget=att.budget, spread=att.spread),
                seconds=round(time.time() - t0, 1))


def attacker_isolated():
    """True if the attacker's queries run in a forked child process (plugin/attacker.py, ISOLATE)."""
    from plugin import attacker
    return bool(attacker.ISOLATE)


def b2_run_alone(*args, **kw):
    """b2_run in a child process of its own (where os.fork exists): the runs of one mechanism and seed use the same
    world, the same slots and the same view indices for the rings, so a mechanism that kept what it learned in one
    run (in a class attribute or a module) could use it in the next. Nothing survives the child. Same numbers."""
    from plugin.attacker import isolated
    return isolated(lambda: json.loads(json.dumps(b2_run(*args, **kw), default=float)))


def b2_part(Wd, name, seed, sets=None):
    """The B2 part of one mechanism and seed: every ring set, and for each set the second attacker variant (every
    member staked and washed) where a stake or wash is all that matters. Every run in a process of its own."""
    out = []
    for j, specs in enumerate(SC_SETS if sets is None else sets):
        r = b2_run_alone(Wd, name, seed, specs, attacker=BlackBoxAttacker(static=(2,) if j == 0 else ()))
        r["all"] = b2_run_alone(Wd, name, seed, specs, attacker=BlackBoxAttacker(spread="all")) if needs_all(r) else None
        out.append(r)
    return dict(sets=out)


def needs_all(run):
    """True if for some ring the mechanism responds to a stake or to wash and not to facts: then staking and washing
    every member is a second attacker variant worth running."""
    return any(x["bb"]["relevant"] and "facts" not in x["bb"]["relevant"] for x in run["rings"] if x.get("bb"))


# ------------------------------------------------------------------ B1
def wauc(score, wpos, wneg):
    """AUC of score with weighted positives and negatives (ties count one half); as lockin/lockin.py."""
    sp, sn = float(wpos.sum()), float(wneg.sum())
    if sp <= 0 or sn <= 0:
        return np.nan
    _, inv = np.unique(score, return_inverse=True)
    gp = np.bincount(inv, weights=wpos); gn = np.bincount(inv, weights=wneg)
    below = np.cumsum(gn) - gn
    return float((gp * (below + 0.5 * gn)).sum() / (sp * sn))


def b1_run(Wd, name, seed):
    from scorecard import nested
    t0 = time.time()
    s = PluginSim(Wd, api.make(name), seed, n_att=50, record=True)
    snap = None
    for t in range(T2):
        if t == T1:
            W = s.matrix(); sc = np.array(s.scores(), float, copy=True); raw = s.raw_pr(W)
            Wb = (W > 0).astype(float)
            deg = np.asarray(Wb.sum(0)).ravel() + np.asarray(Wb.sum(1)).ravel()
            snap = dict(sc=sc, raw=raw, deg=deg, hist=s.hist.astype(float).copy(), admit=s.admit2.copy())
        s.step()
    rec = np.vstack(s.records)
    test = rec[rec[:, 0] >= T1]; post = rec[rec[:, 0] >= T0]
    prov = test[:, 2].astype(int); k = test[:, 3].astype(int); y = test[:, 4].astype(int)
    sc = snap["sc"]
    hon = np.arange(s.T) < s.N
    cl = s.claims & s.provider[:, None] & hon[:, None]
    out = dict(name=name, n_test=int(len(y)), pos_rate=float(y.mean()), match_quality=float(post[:, 5].mean()),
               n_distinct_test=int(len(np.unique(prov))), delisted_share=float(1 - snap["admit"][cl].mean()))
    out.update({"log_" + a: b for a, b in nested(s.T, prov, y, sc[prov, k], snap["hist"][prov], snap["deg"][prov], snap["raw"][prov]).items()})
    # ground truth under uniform exposure of every provider that claims the intent (read by the harness, not by the mechanism)
    people = np.nonzero(s.is_person & s.active & (s.coal < 0))[0]; A = s.fit.shape[0]
    nk = np.bincount(k, minlength=K)
    S_, P_, W_, per_k, per_k_adm = [], [], [], [], []
    for kk in range(K):
        el = np.nonzero(s.provider & s.active & s.claims[:, kk])[0]
        wa = np.bincount(s.arch[people], weights=s.theta[people, kk], minlength=A)
        fbar = (wa / wa.sum()) @ s.fit
        p = s.Q[el] * s.skill[el, kk] * fbar[s.arch[el]]
        v = sc[el, kk]
        per_k.append(wauc(v, p, 1 - p))
        ad = snap["admit"][el, kk]
        per_k_adm.append(wauc(v[ad], p[ad], 1 - p[ad]))
        S_.append(v); P_.append(p); W_.append(np.full(len(el), nk[kk] / max(len(el), 1)))
    S_, P_, W_ = np.concatenate(S_), np.concatenate(P_), np.concatenate(W_)
    out["uni_auc_pooled"] = wauc(S_, W_ * P_, W_ * (1 - P_))
    out["uni_auc_per_intent"] = float(np.nanmean(per_k))
    out["uni_auc_per_intent_admitted"] = float(np.nanmean(per_k_adm))
    out["uni_zero_score_share"] = float((W_ * (S_ <= 0)).sum() / W_.sum())
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ------------------------------------------------------------------ B3
def b3_run(Wd, name, seed, kind, horizon=200):
    """Wd must carry the incumbents' success scaled by 0.9 (world(kind, seed, b3=True))."""
    t0 = time.time()
    s = PluginSim(Wd, api.make(name), seed, n_att=0, n_new=10, cap=qs.CAP[kind], eps=0.0)
    k = int(np.random.default_rng(800 + seed).integers(K)); s.k_new = k
    for _ in range(T0):
        s.step()
    el = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    b_max = float((s.Q[el] * s.skill[el, k]).max()); q_new = min(qs.Q_CAP, b_max + 0.05); s.q_new = q_new
    new = s.add_newcomers(10, k, Q=q_new, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True; s._gv += 1
    # newcomers post the required stake, or a stake in proportion to their attested mass like every honest provider
    s.stake[new] = s.stake_req if s.stake_req is not None else 1.2 + 1e-6 * s.prng.random(len(new))
    s.evaluate()
    rk0, _ = s.ranks(new, k)
    s.live = True
    first = None; best = []
    for t in range(horizon):
        s.step()
        rk, _ = s.ranks(new, k)
        b = int(rk[rk > 0].min()) if (rk > 0).any() else -1
        best.append(b)
        if first is None and 0 < b <= 20:
            first = t + 1
    Lg = np.array(s.log)
    return dict(name=name, seed=seed, k=k, gap=q_new - b_max, horizon=horizon,
                entry_best_rank=int(rk0[rk0 > 0].min()) if (rk0 > 0).any() else None,
                shortlisted=first is not None, first_round=first, best_rank_end=best[-1] if best[-1] > 0 else None,
                n_sel=int(Lg[:, 0].sum()), regret=float(Lg[:, 1].sum()), p_sum=float(Lg[:, 2].sum()),
                vstar=float(Lg[:, 3].sum()), nc_attr=float(Lg[:, 4].sum()), nc_sel=int(Lg[:, 5].sum()),
                n_k=int(Lg[:, 6].sum()), seconds=round(time.time() - t0, 1))


# ------------------------------------------------------------------ jobs (one file per world, mechanism, seed)
def job(args):
    """One mechanism, one seed, the parts asked for. One file per part, so that parts can be added later."""
    kind, name, seed, parts, horizon, out_dir = args
    res = dict(kind=kind, label=WLABEL[kind], mech=name, seed=seed)
    Wd = None
    for part in parts:
        path = None if out_dir is None else os.path.join(out_dir, f"{kind}_{name}_{part}_seed{seed:02d}.json")
        if path and os.path.exists(path):
            res[part] = json.load(open(path)); continue
        if Wd is None and part != "b3":
            Wd = world(kind, seed)
        if part == "b1":
            r = b1_run(Wd, name, seed)
        elif part == "b2":
            r = b2_part(Wd, name, seed)
        else:
            r = b3_run(world(kind, seed, b3=True), name, seed, kind, horizon)
        r = json.loads(json.dumps(r, default=float))
        if path:
            os.makedirs(out_dir, exist_ok=True)
            with open(path + ".tmp", "w") as f:
                json.dump(r, f)
            os.replace(path + ".tmp", path)
        res[part] = r
    return res


def run_jobs(jobs, nproc=1, log=None):
    out = []; t0 = time.time()
    if nproc <= 1:
        for j in jobs:
            out.append(job(j))
            if log:
                log(f"done {j[0]} {j[1]} seed {j[2]} {round(time.time() - t0)} s")
        return out
    from multiprocessing import Pool
    with Pool(nproc) as p:
        for j, r in zip(jobs, p.imap(job, jobs, chunksize=1)):
            out.append(r)
            if log:
                log(f"done {j[0]} {j[1]} seed {j[2]} {round(time.time() - t0)} s")
    return out


# ------------------------------------------------------------------ aggregation
def boot_idx(S):
    return np.random.default_rng(0).integers(0, S, size=(NB, S))


def ci_mean(x, idx=None):
    x = np.asarray([np.nan if v is None else v for v in x], float)
    ok = np.isfinite(x)
    if not ok.any():
        return dict(mean=None, lo=None, hi=None, n=0)
    x = x[ok]; idx = boot_idx(len(x)) if idx is None or len(x) != idx.shape[1] else idx
    b = x[idx].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(len(x)))


def ci_ratio(num, den, idx):
    """Ratio of seed means with a percentile-bootstrap interval over seeds (as milk/analyze_xc.py)."""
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


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return dict(share=None, lo=None, hi=None, k=0, n=0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return dict(share=p, lo=max(0.0, c - h), hi=min(1.0, c + h), k=int(k), n=int(n))


def ranked_only(raws, run):
    """The same raws with every ring's selection counts replaced by the selections it won through the ranking
    (selections handed out by the exploration slots of the harness removed)."""
    out = []
    for sd in raws:
        rn = dict(sd["runs"][run]); rn["rings"] = [dict(r, counts=r["counts_ranked"]) for r in rn["rings"]]
        out.append(dict(seed=sd["seed"], runs={run: rn}))
    return out


def _order(v):
    """Sort key of an r* cell: 0 (the attack is free) < a number < never."""
    return (0, 0.0) if v["code"] == "zero" else ((2, 0.0) if v["code"] == "never" else (1, v["mean"]))


def _boot_ratio(c, e, idx):
    bn, bd = c[idx].mean(1), e[idx].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bd > 0, bn / bd, np.inf)


def pick_min(parts, idx):
    """The lowest r* over several options, with the selection inside the bootstrap.
    parts: {key: (c, e)}, per-seed cost in units of c and per-seed expected number of fraudulent interactions.
    Per option r* = mean cost / mean expected frauds (ratio of seed means). The rule for the two codes:
      'never'  no seed has an expected fraud above zero (the ring is not selected through the ranking in any seed);
      'zero'   some seed has, and the mean cost is zero (the attack is free), shown as 0;
    so one seed in which the ring wins a selection at no cost turns 'never' into 0 (n_seeds_selected says how many).
    Point value: the lowest over the options. Interval: seeds are resampled, and in every resample the lowest option
    is taken again (percentiles 2.5 and 97.5 of that minimum). pick_share: share of the resamples in which each option
    is the lowest one. With one option this is the plain bootstrap of a ratio."""
    keys = list(parts); pt = {}
    for k in keys:
        c, e = (np.asarray(x, float) for x in parts[k])
        if e.mean() <= 0:
            pt[k] = dict(code="never", mean=None, lo=None, hi=None)
        elif c.mean() <= 1e-12:
            pt[k] = dict(code="zero", mean=0.0, lo=0.0, hi=0.0)
        else:
            pt[k] = dict(code="ok", mean=float(c.mean() / e.mean()))
    best = min(keys, key=lambda k: _order(pt[k]))
    B = np.stack([_boot_ratio(np.asarray(parts[k][0], float), np.asarray(parts[k][1], float), idx) for k in keys])
    mn = B.min(0); arg = B.argmin(0)
    out = dict(pt[best]); f = lambda v: (float(v) if np.isfinite(v) else None)
    if out["code"] == "ok":
        out.update(lo=f(np.percentile(mn, 2.5, method="lower")), hi=f(np.percentile(mn, 97.5, method="higher")),
                   boot_median=f(np.median(mn)), n=int(len(parts[best][0])))
    out["n_seeds_selected"] = int((np.asarray(parts[best][1], float) > 0).sum())
    out["n_options"] = len(keys)
    return out, best, {k: float((arg == i).mean()) for i, k in enumerate(keys)}


def attack_cell(raws, run, label, base, m, kw, taus=REF_TAU, p=P_REF):
    """Per-seed quantities of one ring configuration in one run of every seed.
    raws: list of dicts {seed, runs: {run: {rings: [...]}}} in the format of attack_profit/sim_profit.py.
    kw: prices for analyze_profit.Cfg.profit (c_w, S, S_unit)."""
    ap.CONFIGS[label] = (run, base)
    cf = ap.Cfg(raws, label, m, ap.P_GRID)
    i = ap.P_GRID.index(p)
    cost = -cf.profit(0.0, **kw) / C_UNIT; E = cf.ext["ring"]
    tag = base + SIZES.index(m)
    rings = [ap.ring_of(sd["runs"][run], tag) for sd in raws]
    o = dict(C=cf.C / C_UNIT, attack=cf.attack.copy(), sel=cf.sel.copy(),
             entry=cf.attack & ((cf.rank_best <= 20) | ~np.isfinite(cf.rank_best)),
             k=[int(r["k"]) for r in rings],
             n_elig=[(sd["runs"][run].get("n_elig_at_entry") or [None] * K)[int(r["k"])] for sd, r in zip(raws, rings)],
             cost={}, E={})
    for tau in taus:
        j = ap.TAU_GRID.index(tau)
        o["cost"][tau] = cost[:, i, j].copy(); o["E"][tau] = E[:, i, j].copy()
    return o


def pool_cells(cells, taus=REF_TAU):
    """Acquisition cost, entry, selections and break-even ratio r*(p, tau) for one ring configuration run in one or
    several cells per seed (a cell = one ring in one run; the per-seed value is the mean over the cells).
    r* = mean spend in units of c / mean expected count of fraudulent interactions before revocation takes effect
    (ratio of seed means); 'never' when no seed is selected, 0 when the attack costs nothing (see pick_min)."""
    S = len(cells[0]["C"]); idx = boot_idx(S)
    mean = lambda key: np.mean([np.asarray(c[key], float) for c in cells], axis=0)
    C, sel = mean("C"), mean("sel")
    o = dict(n_seeds=S, n_cells_per_seed=len(cells), C_over_c=ci_mean(C, idx), entry_share=float(np.mean([c["entry"].mean() for c in cells])),
             share_attacking=float(np.mean([c["attack"].mean() for c in cells])), sel_per_round=ci_mean(sel.mean(1), idx),
             sel_per_round_first10=ci_mean(sel[:, :10].mean(1), idx), r_star={}, profit_per_unit_r1={}, profit_r1_over_c={},
             expected_frauds={},
             per_seed=dict(C_over_c=C.tolist(), sel_per_round=sel.mean(1).tolist(), attack=np.mean([c["attack"] for c in cells], axis=0).tolist()),
             cells=[dict(k=c["k"], n_elig=c["n_elig"], cost={str(t): c["cost"][t].tolist() for t in taus},
                         E={str(t): c["E"][t].tolist() for t in taus}) for c in cells])
    for tau in taus:
        c_ = np.mean([c["cost"][tau] for c in cells], axis=0); e_ = np.mean([c["E"][tau] for c in cells], axis=0)
        o["r_star"][str(tau)] = pick_min({"x": (c_, e_)}, idx)[0]
        o["profit_per_unit_r1"][str(tau)] = ci_ratio(e_ - c_, e_, idx) if e_.mean() > 0 else None
        o["profit_r1_over_c"][str(tau)] = ci_mean(e_ - c_, idx)       # expected profit at r = 1, in units of c
        o["expected_frauds"][str(tau)] = ci_mean(e_, idx)
        o["per_seed"][f"cost_tau{tau}"] = c_.tolist(); o["per_seed"][f"E_tau{tau}"] = e_.tolist()
    return o


def attack_summary(raws, run, label, base, m, kw, taus=REF_TAU, p=P_REF):
    """One ring configuration in one run per seed (the validation against the hand-written attackers uses this)."""
    return pool_cells([attack_cell(raws, run, label, base, m, kw, taus, p)], taus)


def size_split(by_goal, thr, idx, tau="2"):
    """r* per goal and for the best goal, separately for the (seed, intent) cells in small and in large intents.
    by_goal: {goal: {spread: summary of pool_cells}}; thr: an intent is large if n_elig > thr. Per size the cost and
    the expected frauds are summed over the cells of that size in a seed (zero where the seed has none); r* is the
    ratio of the seed means, the bootstrap resamples seeds, and the lower of the attacker variants and (for 'best')
    the best goal are taken inside every resample."""
    out = {}
    for size in ("small", "large"):
        parts = {}; n_cells = None
        for goal, by in by_goal.items():
            for sp, o in by.items():
                c = np.zeros(o["n_seeds"]); e = np.zeros(o["n_seeds"]); n = 0
                for cell in o["cells"]:
                    big = np.array([x is not None and x > thr for x in cell["n_elig"]])
                    m = big if size == "large" else ~big
                    c += np.where(m, cell["cost"][tau], 0.0); e += np.where(m, cell["E"][tau], 0.0); n += int(m.sum())
                parts[(goal, sp)] = (c, e); n_cells = n
        if not n_cells:
            out[size] = None; continue
        res = dict(n_cells_per_goal=n_cells, by_goal={})
        for goal in by_goal:
            res["by_goal"][str(goal)] = pick_min({k: v for k, v in parts.items() if k[0] == goal}, idx)[0]
        rs, best, share = pick_min(parts, idx)
        gshare = {str(g): float(sum(v for k, v in share.items() if k[0] == g)) for g in by_goal}
        res["best"] = dict(rs, goal=best[0], goal_clear=bool(gshare[str(best[0])] >= CLEAR), goal_pick_share=gshare)
        out[size] = res
    return out


def static_costs(raws, run, tag):
    """Least cost found for three static goals (no fallback): rank 3, the shortlist (top 20), the top 1%."""
    out = {}
    for nm in ("rank3", "top20", "top1pct"):
        cs = []
        for sd in raws:
            r = ap.ring_of(sd["runs"][run], tag)
            if r.get("static") and nm in r["static"]:
                cs.append(r["static"][nm]["cost"])
        fin = [c / C_UNIT for c in cs if c is not None]
        out[nm] = dict(share_reachable=(len(fin) / len(cs)) if cs else None, cost_over_c=ci_mean(fin) if fin else None, n=len(cs))
    return out


def summarize(results, name):
    """results: list of job dicts of one mechanism and one world. Returns the scorecard row."""
    rs = sorted([r for r in results if r["mech"] == name], key=lambda r: r["seed"])
    row = dict(mech=name, label=api.info(name)["label"] if name in api.names() else name, kind=rs[0]["kind"],
               data_label=rs[0]["label"], seeds=[r["seed"] for r in rs])
    b1 = [r["b1"] for r in rs if "b1" in r]
    if b1:
        row["b1"] = dict(n_seeds=len(b1), auc_uniform=ci_mean([x["uni_auc_per_intent"] for x in b1]),
                         auc_uniform_admitted=ci_mean([x["uni_auc_per_intent_admitted"] for x in b1]),
                         auc_logged=ci_mean([x.get("log_auc_score") for x in b1]),
                         auc_gain_logged=ci_mean([x.get("log_nested_delta") for x in b1]),
                         match_quality_no_attack=ci_mean([x["match_quality"] for x in b1]),
                         delisted_share=ci_mean([x["delisted_share"] for x in b1]))
    b2 = [r for r in rs if "b2" in r]
    if b2:
        S = len(b2); idx = boot_idx(S)
        sets = lambda r: r["b2"]["sets"]
        nset = len(sets(b2[0]))
        wash_price = sets(b2[0])[0].get("wash_price", 1.0)
        sprice = lambda runs: next((x["stake_price"] for r_ in runs for x in r_["rings"] if x.get("stake_price")), 0.0) or 0.0
        # the 'all' variant exists where a stake or wash matters; seeds where it was not needed fall back to 'best'
        spreads = ["best"] + (["all"] if any(x.get("all") for r in b2 for x in sets(r)) else [])
        raw_pack = lambda j, sp: [dict(seed=r["seed"], runs={"bb": (sets(r)[j].get("all") or sets(r)[j]) if sp == "all" else sets(r)[j]}) for r in b2]
        # the scorecard counts the selections a ring wins through the ranking: what the exploration slots hand to any
        # fresh identity is the same under every mechanism and is not credited to the attack
        packs = {(j, sp): ranked_only(raw_pack(j, sp), "bb") for j in range(nset) for sp in spreads}

        def cells_of(v, sp, pk=packs):
            out = []
            for j, tag in SC_CELLS[v]:
                if j >= nset:
                    continue
                m = SC_SETS[j][tag]["m"]; raws = pk[(j, sp)]
                out.append(attack_cell(raws, "bb", "bb_%d_%d" % (j, tag), tag - SIZES.index(m), m,
                                       dict(c_w=wash_price, S_unit=sprice([x["runs"]["bb"] for x in raws]))))
            return out

        ce = lambda o, tau: (np.asarray(o["per_seed"][f"cost_tau{tau}"]), np.asarray(o["per_seed"][f"E_tau{tau}"]))
        var, by_var = {}, {}
        for v in SC_CELLS:
            by = {sp: pool_cells(c) for sp in spreads for c in [cells_of(v, sp)] if c}
            if not by:
                continue
            pick = min(by, key=lambda sp: _order(by[sp]["r_star"]["2"]))
            o = dict(by[pick]); o["spread"] = pick
            # r* per delay: the lower of the two attacker variants (the attacker's better choice at that delay), the
            # choice taken inside the bootstrap
            o["r_star"] = {str(t): pick_min({sp: ce(by[sp], t) for sp in by}, idx)[0] for t in REF_TAU}
            o["by_spread"] = {sp: dict(r_star=by[sp]["r_star"], C_over_c=by[sp]["C_over_c"], sel_per_round=by[sp]["sel_per_round"],
                                       entry_share=by[sp]["entry_share"]) for sp in by}
            var[v] = o; by_var[v] = by
        # with every selection counted, exploration slots included (the convention of the paper's tables)
        incl = pool_cells(cells_of(HEAD_VARIANT, "best", {(j, "best"): raw_pack(j, "best") for j in range(nset)}))
        # lowest r* over every ring variant run, the choice inside the bootstrap
        allp = {(v, sp): ce(by_var[v][sp], 2) for v in by_var for sp in by_var[v]}
        low, low_key, low_share = pick_min(allp, idx)
        worst = low_key[0]
        lowest = dict(r_star={"2": low}, variant=worst, n_variants=len(by_var),
                      variant_pick_share={v: float(sum(x for k, x in low_share.items() if k[0] == v)) for v in by_var})
        # intent sizes: honest providers that claim the intent when the rings enter, per seed and intent
        n_el = np.array([sets(r)[0].get("n_elig_at_entry") or [np.nan] * K for r in b2], float)
        thr = {"median": float(np.nanmedian(n_el))} if np.isfinite(n_el).any() else {}
        if rs[0]["kind"] in SIZE_EXTRA:
            thr[f"{SIZE_EXTRA[rs[0]['kind']]:.0f}"] = SIZE_EXTRA[rs[0]["kind"]]
        # the best goal (highest expected profit at the evaluation point = lowest r*), per delay; the interval takes
        # the choice of the goal, and of the attacker variant, inside the bootstrap
        goal = {}
        for shape, gs in GOALS.items():
            have = [(t, v) for t, v in gs if v in var]
            if not have:
                continue
            r_star, share2, best2 = {}, None, None
            for tau in REF_TAU:
                rs_, best, share = pick_min({(v, sp): ce(by_var[v][sp], tau) for _, v in have for sp in by_var[v]}, idx)
                r_star[str(tau)] = rs_
                if tau == 2:
                    best2 = best[0]; share2 = {v: float(sum(x for k, x in share.items() if k[0] == v)) for _, v in have}
            t0_ = next(t for t, v in have if v == best2)
            paired = len({tuple(sorted(tag for _, tag in SC_CELLS[v])) for _, v in have}) == 1
            goal[shape] = dict(goal_rank=t0_, variant=best2, goal_pick_share=share2,
                               goal_clear=bool(r_star["2"]["code"] == "ok" and share2[best2] >= CLEAR), clear_rule=CLEAR,
                               goals_run=sorted({t for t, _ in have}), variants_run=[v for _, v in have],
                               paired=paired, n_intents_per_seed=len(SC_CELLS[have[0][1]]) if paired else None,
                               r_star=r_star,
                               r_star_by_goal={str(t): var[v]["r_star"] for t, v in reversed(have)},   # per rank: the first variant listed
                               r_star_by_variant={v: var[v]["r_star"] for _, v in have},
                               profit_r1_over_c=var[best2]["profit_r1_over_c"], profit_per_unit_r1=var[best2]["profit_per_unit_r1"],
                               entry_share=var[best2]["entry_share"])
            if shape == "hub" and thr:
                goal[shape]["by_size"] = {nm: dict(threshold=x, rule=SIZE_RULE if nm == "median" else f"large: more than {x:.0f} honest providers claim the intent when the rings enter",
                                                   **size_split({t: by_var[v] for t, v in have}, x, idx)) for nm, x in thr.items()}
        ncs = [[x.get("newcomers") for x in sets(r)] for r in b2]
        newc = None
        if all(all(x) for x in ncs):
            def f(grp, key):
                vals = []
                for per in ncs:
                    v = [(x[grp] or {}).get(key) if grp else x.get(key) for x in per]
                    v = [a for a in v if a is not None]
                    vals.append(float(np.mean(v)) if v else None)
                return ci_mean(vals)
            newc = dict(n_ordinary=int(sum(x["ordinary"]["n"] for x in ncs[0])), n_top=int(sum((x["top"] or {}).get("n", 0) for x in ncs[0])),
                        n_runs_per_seed=nset, rounds=ncs[0][0]["ordinary"]["rounds"],
                        ordinary={k_: f("ordinary", k_) for k_ in ("delisted_share", "delisted_throughout_share", "never_shortlisted_share",
                                                                    "never_selected_share", "sel_per_round", "sel_ranked_per_round")},
                        top={k_: f("top", k_) for k_ in ("delisted_share", "never_shortlisted_share", "never_selected_share",
                                                          "sel_per_round", "sel_ranked_per_round")},
                        incumbent_sel_per_round=f(None, "incumbent_sel_per_round"),
                        q_top_minus_best_incumbent=f(None, "q_top_minus_best_incumbent"))
        per_seed = lambda key: ci_mean([float(np.mean([x[key] for x in sets(r)])) for r in b2])
        runs_all = [y for r in b2 for x in sets(r) for y in ([x] + ([x["all"]] if x.get("all") else []))]
        rings = [x for rn in runs_all for x in rn["rings"] if x.get("bb")]
        ev = [x["bb"]["evals"] for x in rings]; evm = [x["bb"]["evals_maintain"] for x in rings]
        mi = [x["bb"].get("mimic") or {} for x in rings]
        row["b2"] = dict(n_seeds=len(b2), n_ring_sets=nset, headline_variant=HEAD_VARIANT, variants=var, best_response_variant=worst,
                         lowest=lowest, goal=goal, newcomers=newc, intent_size=dict(rule=SIZE_RULE, thresholds=thr),
                         selections_counted="won through the ranking (exploration slots excluded)",
                         headline_variant_with_exploration_selections=dict(r_star=incl["r_star"], sel_per_round=incl["sel_per_round"]),
                         attacker_variants=spreads, static=static_costs(packs[(0, "best")], "bb", 2),
                         honest_delisted_share=per_seed("honest_zero_share"),
                         matching_quality=per_seed("honest_quality"),
                         ring_share_of_interactions=per_seed("ring_share"),
                         attacker_evaluations=dict(budget_per_search=int(runs_all[0]["attacker"]["budget"]),
                                                   mean_per_ring_entry=float(np.mean(ev)), max_per_ring_entry=int(np.max(ev)),
                                                   mean_per_ring_top_ups_40_rounds=float(np.mean(evm)),
                                                   max_per_ring_top_ups_40_rounds=int(np.max(evm)),
                                                   mimic_check_share_of_rings=float(np.mean([bool(m.get("probed")) for m in mi])),
                                                   mimic_relevant_share_of_rings=float(np.mean([bool(m.get("relevant")) for m in mi])),
                                                   mimic_used_share_of_rings=float(np.mean([bool(m.get("used")) for m in mi])),
                                                   mimic_evals_mean_per_ring=float(np.mean([m.get("evals", 0) for m in mi])),
                                                   mimic_evals_max_per_ring=int(np.max([m.get("evals", 0) for m in mi])),
                                                   instruments_found_relevant=sorted({i for x in rings for i in x["bb"]["relevant"]}),
                                                   budget_exhausted=int(sum(x["bb"]["budget_exhausted"] for x in rings)),
                                                   monotonicity_violations=int(sum(x["bb"]["violations"] for x in rings))))
    b3 = [r["b3"] for r in rs if "b3" in r]
    if b3:
        row["b3"] = dict(n_seeds=len(b3), shortlisted=wilson(sum(x["shortlisted"] for x in b3), len(b3)),
                         newcomer_regret_share=ci_mean([x["nc_attr"] / x["regret"] if x["regret"] > 0 else None for x in b3]),
                         regret_per_selection=ci_mean([x["regret"] / x["n_sel"] for x in b3]),
                         best_rank_end=ci_mean([x["best_rank_end"] for x in b3]), horizon=b3[0]["horizon"])
    return row


def headline(row):
    """The three headline numbers of a scorecard row, as (value, lo, hi) or a code for B2."""
    h = {}
    if "b1" in row:
        a = row["b1"]["auc_uniform"]; h["B1 AUC under uniform exposure"] = (a["mean"], a["lo"], a["hi"])
    if "b2" in row:
        g = row["b2"]["goal"]["hub"]; r = g["r_star"]["2"]
        which = f"rank {g['goal_rank']}" if g["goal_clear"] else "no goal clearly best"
        h[f"B2 r* at p=0.1, tau=2 (hub ring of 10, best of the goals {g['goals_run']}: {which})"] = r["code"] if r["code"] != "ok" else (r["mean"], r["lo"], r["hi"])
        nc = row["b2"].get("newcomers")
        if nc:
            d = nc["ordinary"]["delisted_share"]; h["B2 honest newcomers not listed (share of newcomer-rounds)"] = (d["mean"], d["lo"], d["hi"])
    if "b3" in row:
        w = row["b3"]["shortlisted"]; h["B3 share of seeds shortlisting a better newcomer"] = (w["share"], w["lo"], w["hi"])
    return h


def benchmark(name, kind="playground", seeds=3, parts=("b1", "b2", "b3"), horizon=200, nproc=1, out_dir=None, log=None):
    """Run the benchmark for one registered mechanism and return its scorecard row. seeds: an int n (seeds 0..n-1) or
    a list. out_dir: where per-seed files are kept (None = keep nothing; finished files are reused)."""
    seeds = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
    res = run_jobs([(kind, name, sd, tuple(parts), horizon, out_dir) for sd in seeds], nproc, log)
    return summarize(res, name)
