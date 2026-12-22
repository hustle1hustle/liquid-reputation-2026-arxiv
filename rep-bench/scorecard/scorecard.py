"""A7: the benchmark applied to its own baselines (simulated B1 and B3 for every mechanism of the scorecard).

Forest world = SIMULATION SEEDED BY REAL DATA. Nothing here reads or writes a user id: nodes are integer indices and
the outputs are per-run aggregates.

The ranker is swapped inside the dynamic loop by reusing MSim.scores (and its seed sets, admission filter, review
counts and stake vector) from attack_profit/sim_profit.py. No ring is added in any run.

Part b1 (protocol of dyn.job_main / q2_eval in core, no attack): 45 rounds under the mechanism's own
selection (top 20 by its score, chosen in proportion to the score, 5% of selections uniform over providers with fewer
than 5 interactions, as in the harness); the score is frozen at round 30; labels are the successes of rounds 30 to 44.
Reported per run: held-out AUC of the frozen score, nested provider-grouped logistic gain over log activity, log degree
and log raw PageRank, and two quantities with no selection bias: the AUC of the frozen score for true success
probability when every provider that claims the intent is exposed uniformly (exact, weights p and 1 - p), and the
nested gain on a uniform-exposure draw of the same size.

Part b3 (design of q3_strict.py, psi = 1, no exploration): incumbents' success scaled by 0.9, ten newcomers 0.05 above
the best eligible incumbent enter one intent at round 10 (one claim, mass 1.2, invited by a random person), capacity 25
per provider per intent per round, 200 rounds, regret against the capacity-capped oracle. The mechanism's ranker runs
from round 0. With no exploration there is no fresh pool, so the exit threshold X (5 or infinity) does not enter.

Mechanisms: conserved (rule b), twohop (rule c), geometric (rule a), raw, tr_fixed, tr_open1, tr_open2, eigentrust,
sr_filter, review, stake_rank; b3 only: stake_rank_buy (the newcomers post the 20th highest stake of their intent).
Stake S with ranking by standing is the conserved run by construction (every honest incumbent stakes, and the stake
does not enter the ranking) and is not simulated separately.

Usage (resumable, finished jobs are skipped):
  NPROC=4 python scorecard.py            all parts, forest
  NPROC=4 python scorecard.py playground b1 (main only) and b3 on the synthetic graph (kappa = 0,
                                                                    joint mass; without tr_open1, tr_open2, sr_filter)
  A7_PARTS=b1main A7_SEEDS_B1=1 A7_GROUPS=core ... scorecard.py  subsets
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
A2 = os.path.normpath(os.path.join(HERE, "..", "attack_profit"))
A3 = os.path.normpath(os.path.join(HERE, "..", "lockin"))
for p_ in (ABM, A2, A3):
    sys.path.insert(0, p_)
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from common import K, load
from worlds import forest_world, playground_world
from sim import Sim
import sim_profit as sp_
import q3_strict as qs
from lockin import wauc

OUT = os.path.join(HERE, "out")
T0, T1, T2 = 10, 30, 45
H3 = int(os.environ.get("A7_HORIZON", 200))
# name -> (mechanism in sim_profit, transport rule, tau_open)
MECHS = {
    "conserved": ("conserved", "b", 1.0), "twohop": ("conserved", "c", 1.0), "geometric": ("conserved", "a", 1.0),
    "raw": ("raw", "b", 1.0), "tr_fixed": ("tr_fixed", "b", 1.0), "tr_open1": ("tr_open", "b", 1.0),
    "tr_open2": ("tr_open", "b", 2.0), "eigentrust": ("eigentrust", "b", 1.0), "sr_filter": ("sr_filter", "b", 1.0),
    "review": ("review", "b", 1.0), "stake_rank": ("stake_rank", "b", 1.0), "stake_rank_buy": ("stake_rank", "b", 1.0),
}
GROUPS = {"core": ["conserved", "raw", "tr_fixed", "eigentrust", "sr_filter", "review", "stake_rank"],
          "trx": ["tr_open1", "tr_open2"], "transport": ["twohop", "geometric"]}
LAMNAME = {"main": "main", "sens": "timing_adjusted"}
# synthetic world: the seed rules of tr_open and the SybilRank seeds are defined on forest facts (as in sim_profit.py)
PG_GROUPS = {"core": ["conserved", "raw", "tr_fixed", "eigentrust", "review", "stake_rank"], "trx": [], "transport": ["twohop", "geometric"]}
WLABEL = {"forest": "SIMULATION SEEDED BY REAL DATA", "playground": "SYNTHETIC"}
PRE = {"forest": "", "playground": "pg_"}


def init_mech(s, seed):
    """The mechanism state of MSim.__init__ (sim_profit.py), same random stream."""
    T, N = s.T, s.N
    s.rings = []; s.is_member = np.zeros(T, bool); s.rawq = np.ones(T); s.admit = np.ones(T, bool); s.aux = None
    prng = np.random.default_rng(700 + seed)
    perm = prng.permutation(N)
    order = perm[np.argsort(-s.mass[:N][perm], kind="stable")]
    s.trusted = np.sort(order[:sp_.N_TRUSTED])
    s.pseed = np.zeros(T); s.pseed[s.trusted] = 1.0
    s.sr_seeds = np.nonzero(s.mass[:N] >= sp_.SR_SEED_MASS - 1e-9)[0]
    s.stake = np.zeros(T); s.stake[:N] = s.mass[:N] + 1e-6 * prng.random(N)
    s.prng = prng


def col(sc, idx, k):
    return sc[idx, k] if sc.ndim == 2 else sc[idx]


# ------------------------------------------------------------------ B1
class B1Sim(sp_.MSim):
    def __init__(self, world, mech, seed, rule, tau_open):
        self.mech = mech; self.tau_open = tau_open
        Sim.__init__(self, world, rule=rule, w=0.5, seed=seed, n_att=50, kappa=0.0, p_det=0.1, tau=3)
        init_mech(self, seed)

    def step(self):
        """Sim.step with the ranker swapped (as MSim.step) and the interaction record kept."""
        rng = self.rng; t = self.t
        sc = self.scores()
        R = self.Wd["R"]
        people = np.nonzero(self.is_person & self.active & (self.coal < 0))[0]
        req = rng.choice(people, size=R)
        th = self.theta[req]; u = rng.random(R)[:, None]
        intent = (th.cumsum(1) < u).sum(1).clip(0, K - 1)
        prov = -np.ones(R, int)
        for k in range(K):
            rq = np.nonzero(intent == k)[0]
            if len(rq) == 0:
                continue
            elig = np.nonzero(self.provider & self.active & self.claims[:, k] & self.admit)[0]
            if len(elig) == 0:
                continue
            L = min(self.L, len(elig))
            short = elig[np.argpartition(-col(sc, elig, k), L - 1)[:L]]
            w = np.maximum(col(sc, short, k), 1e-300)
            choice = rng.choice(short, size=len(rq), p=w / w.sum())
            if self.eps > 0:
                fresh = elig[(self.hist[elig] < 5) & (self.mass[elig] >= self.fresh_gate)]
                ex = rng.random(len(rq)) < self.eps
                if len(fresh) and ex.any():
                    choice[ex] = rng.choice(fresh, size=ex.sum())
            prov[rq] = choice
        ok = (prov >= 0) & (prov != req)
        req, prov, intent = req[ok], prov[ok], intent[ok]
        p = self.Q[prov] * self.skill[prov, intent] * self.fit[self.arch[req], self.arch[prov]]
        succ = rng.random(len(req)) < p
        self._add_interactions(req, prov, succ)
        np.add.at(self.hist, prov, 1)
        self.records.append(np.c_[np.full(len(req), t), req, prov, intent, succ, p])
        self.t += 1


def nested(T, prov, y, score, act, deg, raw):
    """dyn.q2_eval, with the mechanism's score in the place of standing."""
    out = {}
    if len(np.unique(y)) < 2:
        return out
    out["auc_score"] = float(roc_auc_score(y, score))
    out["auc_activity"] = float(roc_auc_score(y, act)); out["auc_degree"] = float(roc_auc_score(y, deg))
    out["auc_raw"] = float(roc_auc_score(y, raw))
    X0 = np.c_[np.log1p(act), np.log1p(deg), np.log(raw + 1e-12)]
    X1 = np.c_[X0, np.log(score + 1e-12)]
    grp = (np.random.default_rng(0).permutation(T) % 2)[prov]
    a0, a1 = [], []
    for f in (0, 1):
        tr, te = grp != f, grp == f
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        for X, acc in ((X0, a0), (X1, a1)):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            lr = LogisticRegression(max_iter=500).fit((X[tr] - mu) / sd, y[tr])
            acc.append(roc_auc_score(y[te], lr.decision_function((X[te] - mu) / sd)))
    if a0:
        out["nested_base"] = float(np.mean(a0)); out["nested_plus"] = float(np.mean(a1))
        out["nested_delta"] = out["nested_plus"] - out["nested_base"]
    return out


def b1_run(Wd, name, seed):
    mech, rule, tau_open = MECHS[name]
    t0 = time.time()
    s = B1Sim(Wd, mech, seed, rule, tau_open)
    snap = None
    for t in range(T2):
        if t == T1:
            W = s.matrix(); sc = np.array(s.scores(), float, copy=True); raw = s.raw_pr(W)
            Wb = (W > 0).astype(float)
            deg = np.asarray(Wb.sum(0)).ravel() + np.asarray(Wb.sum(1)).ravel()
            snap = dict(sc=sc, raw=raw, deg=deg, hist=s.hist.astype(float).copy(), admit=s.admit.copy())
        s.step()
    rec = np.vstack(s.records)
    test = rec[rec[:, 0] >= T1]; post = rec[rec[:, 0] >= T0]
    prov = test[:, 2].astype(int); k = test[:, 3].astype(int); y = test[:, 4].astype(int)
    sc = snap["sc"]
    score = sc[prov, k] if sc.ndim == 2 else sc[prov]
    out = dict(name=name, mech=mech, rule=rule, tau_open=tau_open, n_test=int(len(y)), pos_rate=float(y.mean()),
               match_quality=float(post[:, 5].mean()), n_distinct_test=int(len(np.unique(prov))),
               delisted_share=float(1 - snap["admit"][:s.N].mean()))
    out.update({"log_" + a: b for a, b in nested(s.T, prov, y, score, snap["hist"][prov], snap["deg"][prov], snap["raw"][prov]).items()})
    # ---- ground truth under uniform exposure of every provider that claims the intent (no selection bias) ----
    # true success probability of provider j in intent k: Q_j skill_jk times the expected fit over the requesters of
    # the intent (people weighted by their taste for k); in the forest world fit = 1
    people = np.nonzero(s.is_person & s.active & (s.coal < 0))[0]; A = s.fit.shape[0]
    nk = np.bincount(k, minlength=K)
    S_, P_, W_, per_k, per_k_adm = [], [], [], [], []
    F_ = {f: [] for f in ("act", "deg", "raw")}
    els = {}
    for kk in range(K):
        el = np.nonzero(s.provider & s.active & s.claims[:, kk])[0]; els[kk] = el
        wa = np.bincount(s.arch[people], weights=s.theta[people, kk], minlength=A)
        fbar = (wa / wa.sum()) @ s.fit
        p = s.Q[el] * s.skill[el, kk] * fbar[s.arch[el]]
        v = sc[el, kk] if sc.ndim == 2 else sc[el]
        per_k.append(wauc(v, p, 1 - p))
        ad = snap["admit"][el]
        per_k_adm.append(wauc(v[ad], p[ad], 1 - p[ad]))
        S_.append(v); P_.append(p); W_.append(np.full(len(el), nk[kk] / max(len(el), 1)))
        F_["act"].append(snap["hist"][el]); F_["deg"].append(snap["deg"][el]); F_["raw"].append(snap["raw"][el])
    S_, P_, W_ = np.concatenate(S_), np.concatenate(P_), np.concatenate(W_)
    out["uni_auc_pooled"] = wauc(S_, W_ * P_, W_ * (1 - P_))
    out["uni_auc_per_intent"] = float(np.nanmean(per_k))
    out["uni_auc_per_intent_admitted"] = float(np.nanmean(per_k_adm))
    for f in F_:
        out["uni_auc_pooled_" + f] = wauc(np.concatenate(F_[f]), W_ * P_, W_ * (1 - P_))
    out["uni_zero_score_share"] = float((W_ * (S_ <= 0)).sum() / W_.sum())
    ur = np.random.default_rng(9100 + seed)
    up = np.concatenate([ur.choice(els[kk], size=int(nk[kk])) for kk in range(K)])
    uk = np.repeat(np.arange(K), nk)
    ureq = test[:, 1].astype(int)[np.argsort(k, kind="stable")]          # the logged requesters, grouped by intent
    uy = (ur.random(len(up)) < s.Q[up] * s.skill[up, uk] * s.fit[s.arch[ureq], s.arch[up]]).astype(int)
    uscore = sc[up, uk] if sc.ndim == 2 else sc[up]
    out.update({"uni_" + a: b for a, b in nested(s.T, up, uy, uscore, snap["hist"][up], snap["deg"][up], snap["raw"][up]).items()})
    out["seconds"] = round(time.time() - t0, 1)
    return out


def job_b1(args):
    calib, group, seed, kind = args
    path = os.path.join(OUT, f"{PRE[kind]}b1_{calib}_{group}_seed{seed:02d}.json")
    if os.path.exists(path):
        return path
    if kind == "forest":
        Wd = forest_world(seed, load("calibration.json")[LAMNAME[calib]]["lambda"]); names = GROUPS[group]
    else:
        Wd = playground_world(seed, mass_mode="joint"); names = PG_GROUPS[group]
    res = dict(part="b1", kind=kind, calib=calib, lam=LAMNAME[calib] if kind == "forest" else None, group=group, seed=seed,
               label=WLABEL[kind], runs=[b1_run(Wd, nm, seed) for nm in names])
    with open(path, "w") as f:
        json.dump(res, f, default=float)
    return path


# ------------------------------------------------------------------ B3
class B3Sim(sp_.MSim, qs.StrictSim):
    def __init__(self, world, mech, seed, rule, tau_open, cap):
        self.mech = mech; self.tau_open = tau_open
        qs.StrictSim.__init__(self, world, "standing", cap, np.inf, rule=rule, w=0.5, seed=seed, n_new=10, n_att=0,
                              p_det=0.0, tau=3)
        init_mech(self, seed)
        self.sc2 = None

    def step(self):
        """StrictSim.step (capacity, oracle tracking) with the ranker swapped and the admission filter applied."""
        rng = self.rng
        sc = self.scores()
        r = sc if sc.ndim == 2 else np.broadcast_to(sc[:, None], (self.T, K))
        self.sc2 = r
        R = self.Wd["R"]
        people = np.nonzero(self.is_person & self.active & (self.coal < 0))[0]
        req = rng.choice(people, size=R)
        th = self.theta[req]; u = rng.random(R)[:, None]
        intent = (th.cumsum(1) < u).sum(1).clip(0, K - 1)
        prov = -np.ones(R, int)
        eligs = {}
        for k in range(K):
            rq = np.nonzero(intent == k)[0]
            if len(rq) == 0:
                continue
            elig = np.nonzero(self.provider & self.active & self.claims[:, k])[0]
            if len(elig) == 0:
                continue
            eligs[k] = elig                              # the oracle may use every provider that claims the intent
            adm = elig[self.admit[elig]]
            if len(adm) == 0:
                continue
            prov[rq] = self._select_capped(k, rq, req, adm, r, rng)
        ok = (prov >= 0) & (prov != req)
        req, prov, intent = req[ok], prov[ok], intent[ok]
        p = self.p_of(req, prov, intent)
        succ = rng.random(len(req)) < p
        self._add_interactions(req, prov, succ)
        np.add.at(self.hist, prov, 1)
        if self.live:
            self.track(req, prov, intent, p, eligs)
        self.t += 1

    def ranks(self, nodes, k):
        """Rank of each node among admitted providers of intent k (1 + number with a strictly higher score);
        not admitted -> -1."""
        el = np.nonzero(self.provider & self.active & self.claims[:, k] & self.admit)[0]
        srt = np.sort(self.sc2[el, k])
        rk = len(srt) - np.searchsorted(srt, self.sc2[nodes, k], side="right") + 1
        return np.where(self.admit[nodes], rk, -1), len(el)


def b3_run(Wd, name, seed, kind="forest"):
    mech, rule, tau_open = MECHS[name]
    t0 = time.time()
    s = B3Sim(Wd, mech, seed, rule, tau_open, qs.CAP[kind])
    k = int(np.random.default_rng(800 + seed).integers(K)); s.k_new = k
    for t in range(T0):
        s.step()
    el = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    bv = s.Q[el] * s.skill[el, k]
    b_max = float(bv.max()); q_new = min(qs.Q_CAP, b_max + 0.05); s.q_new = q_new
    new = s.add_newcomers(10, k, Q=q_new, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True
    stake_posted = None
    if mech == "stake_rank":
        if name == "stake_rank_buy":      # the newcomers post just above the 20th highest stake of their intent
            lvl = float(np.sort(s.stake[el])[::-1][19]) + 1e-3
            s.stake[new] = lvl + 1e-6 * s.prng.random(len(new)); stake_posted = lvl
        else:                             # stake in proportion to attested mass, as assumed for honest providers
            s.stake[new] = 1.2 + 1e-6 * s.prng.random(len(new)); stake_posted = 1.2
    sc = s.scores()                       # for the conserved run this is the s.standing() call of q3_strict.job
    s.sc2 = sc if sc.ndim == 2 else np.broadcast_to(sc[:, None], (s.T, K))
    rk0, n_adm0 = s.ranks(new, k)
    v_el = s.sc2[el, k]; v_new = s.sc2[new, k]
    entry = dict(n_elig=int(len(el)), n_admitted_elig=int(n_adm0 - s.admit[new].sum()),
                 newcomers_admitted=int(s.admit[new].sum()), newcomers_positive_score=int((v_new > 0).sum()),
                 incumbents_positive_score=int((v_el > 0).sum()),
                 best_rank=int(rk0[rk0 > 0].min()) if (rk0 > 0).any() else None,
                 mean_rank=float(rk0[rk0 > 0].mean()) if (rk0 > 0).any() else None,
                 incumbents_above_best=int((v_el[s.admit[el]] > v_new.max()).sum()),
                 incumbents_tied_best=int((v_el[s.admit[el]] == v_new.max()).sum()),
                 score_20th=float(np.sort(v_el[s.admit[el]])[::-1][19]), score_best_newcomer=float(v_new.max()))
    s.live = True
    best, first = [], None
    for t in range(H3):
        s.step()
        rk, _ = s.ranks(new, k)
        b = int(rk[rk > 0].min()) if (rk > 0).any() else -1
        best.append(b)
        if first is None and 0 < b <= 20:
            first = t + 1
    rkE, n_admE = s.ranks(new, k)
    Lg = np.array(s.log)
    out = dict(name=name, mech=mech, rule=rule, tau_open=tau_open, seed=seed, k=k, b_max=b_max, q_new=q_new,
               gap=q_new - b_max, stake_posted=stake_posted, entry=entry,
               shortlisted=first is not None, first_round=first,
               best_rank_end=best[-1] if best[-1] > 0 else None,
               mean_rank_end=float(rkE[rkE > 0].mean()) if (rkE > 0).any() else None,
               best_rank_min=int(min([b for b in best if b > 0])) if any(b > 0 for b in best) else None,
               newcomers_admitted_end=int(s.admit[new].sum()), n_admitted_elig_end=int(n_admE),
               n_sel=int(Lg[:, 0].sum()), regret=float(Lg[:, 1].sum()), p_sum=float(Lg[:, 2].sum()),
               vstar=float(Lg[:, 3].sum()), nc_attr=float(Lg[:, 4].sum()), nc_sel=int(Lg[:, 5].sum()),
               n_k=int(Lg[:, 6].sum()), nc_sel_by50=[int(Lg[i:i + 50, 5].sum()) for i in range(0, H3, 50)],
               seconds=round(time.time() - t0, 1))
    return out


def job_b3(args):
    _, group, seed, kind = args
    path = os.path.join(OUT, f"{PRE[kind]}b3_{group}_seed{seed:02d}.json")
    if os.path.exists(path):
        return path
    if kind == "forest":
        Wd = dict(forest_world(seed, load("calibration.json")["main"]["lambda"])); names = GROUPS[group]
    else:
        Wd = dict(playground_world(seed)); names = PG_GROUPS[group]
    Wd["Q"] = qs.S_SCALE * np.asarray(Wd["Q"], float)
    names = names + (["stake_rank_buy"] if group == "core" else [])
    res = dict(part="b3", kind=kind, group=group, seed=seed, horizon=H3, label=WLABEL[kind],
               runs=[b3_run(Wd, nm, seed, kind) for nm in names])
    with open(path, "w") as f:
        json.dump(res, f, default=float)
    return path


def job(args):
    return job_b3(args) if args[0] == "b3" else job_b1(args)


if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    kind = sys.argv[1] if len(sys.argv) > 1 else "forest"
    parts = os.environ.get("A7_PARTS", "b1main,b3,b1sens" if kind == "forest" else "b1main,b3").split(",")
    groups = os.environ.get("A7_GROUPS", "core,trx,transport" if kind == "forest" else "core,transport").split(",")
    n1 = int(os.environ.get("A7_SEEDS_B1", 20)); n3 = int(os.environ.get("A7_SEEDS_B3", 10))
    jobs = []
    for g in groups:                       # every core mechanism first, then the variants; the costly b3 transport runs last
        for pt in (sorted(parts, key=lambda x: x == "b3") if g == "transport" else parts):
            if pt == "b3":
                jobs += [("b3", g, sd, kind) for sd in range(n3)]
            else:
                jobs += [(pt[2:], g, sd, kind) for sd in range(n1)]
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for path in p.imap_unordered(job, jobs, chunksize=1):
            print("done", os.path.basename(path), round(time.time() - t0), "s", flush=True)
    print("all done", round(time.time() - t0), "s")
