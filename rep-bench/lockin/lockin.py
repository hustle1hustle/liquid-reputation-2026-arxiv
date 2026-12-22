"""A3: the feedback loop in Q3 (performative selection, selective labels, incumbent lock-in and its cost).

Builds on StrictSim in core/q3_strict.py and keeps its design: same worlds and seeds,
uniform scale 0.9 on incumbent success, ten newcomers 0.05 above the best eligible incumbent entering one intent at
round 10 with one claim and mass 1.2, capacity cap per provider per intent per round (forest 25, synthetic 9), the
capacity-capped oracle as the regret reference, history scale psi = 1, newcomers stay fresh (X = inf).

Policies
  standing        top 20 by standing, chosen in proportion to standing (eps = 0; identical run to "standing" in tab:q3)
  reserve eps     reserved slot: share eps of selections goes to fresh providers, weighted by seed mass (forest) or
                  seed mass times profile fit (synthetic). eps = 0.1 is identical to "reserved slot 10%" in tab:q3.
  thompson        Thompson sampling with the optimistic prior for fresh providers (as in tab:q3)

Parts (each job = one world, one seed, one part; the policies of a part run from one deep-copied entry state)
  A   standing, reserve 0.1, thompson                      (experiments 1, 3, 4)
  B   reserve 0.01, 0.02, 0.05, 0.2                         (experiments 1, 3, 4)
  C   head-start randomisation under standing, reserve 0.1, thompson   (experiment 2)
  D   delayed feedback D in {5, 20} under reserve 0.1 and thompson      (experiment 5; D = 0 is part A)

Head-start randomisation (part C). At entry, among eligible incumbents of the newcomers' intent that are not in the
top 20 and whose true success probability is within 0.01 of the median true success probability of the entry top 20
(a band 0.02 wide), up to 30 are drawn and assigned at random, balanced, to a head start of h in HEAD_LEVELS
interactions. A head start is h interactions with requesters drawn as in the simulation (people, in proportion to
their taste for the intent), with outcomes drawn from the provider's true success probability, added to the attested
record, the activity count and the bandit counts. Assignment uses its own random stream.

Delayed feedback (part D). The outcome of a round-t interaction enters the attested record and the bandit counts
D rounds late (D = 0: before the next round, as in the base model). The activity count (fresh status) updates at once.

True quality of provider j in intent k: the expected success probability over the requesters of the intent,
q_jk = 0.9 Q_j skill_jk * mean fit (requesters weighted by their taste for k); for a newcomer q_new. In the forest
world fit = 1, so q_jk = 0.9 Q_j skill_jk.

All extra bookkeeping reads state and uses separate random streams, so the simulation's own random stream is the one
of q3_strict.py. Aggregates only; no ids are written. Per-run output is per-round summaries, never interaction logs.

Run:  NPROC=4 python lockin.py            (all parts, resumable: finished jobs are skipped)
      LOCK_PARTS=A LOCK_SEEDS=1 LOCK_HORIZON=20 ... lockin.py forest   (smoke test)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, time, copy, json
import numpy as np
from scipy.stats import rankdata
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.join(HERE, "..", "core")
sys.path.insert(0, ABM)
import q3_exposure as qx
import q3_strict as qs
from common import K

T0 = 10
H = int(os.environ.get("LOCK_HORIZON", 200))
SEEDS = list(range(int(os.environ.get("LOCK_SEEDS", 10))))
PARTS = os.environ.get("LOCK_PARTS", "A,B,C,D").split(",")
OUT = os.path.join(HERE, os.environ.get("LOCK_OUT", "out"))
HEAD_LEVELS = [0, 50, 100, 200, 400]
HEAD_N = 30
HEAD_BAND = 0.01
CHECK = sorted(set([1] + list(range(10, H + 1, 10))))        # live rounds (1-based) at which checkpoints are taken
TOPSET = sorted(set(c for c in (1, 10, 50, 100, H) if c <= H))

PART_CFG = {
    "A": [("standing", 0.0, 0, False), ("reserve", 0.10, 0, False), ("thompson", 0.0, 0, False)],
    "B": [("reserve", 0.01, 0, False), ("reserve", 0.02, 0, False), ("reserve", 0.05, 0, False), ("reserve", 0.20, 0, False)],
    "C": [("standing", 0.0, 0, True), ("reserve", 0.10, 0, True), ("thompson", 0.0, 0, True)],
    "D": [("reserve", 0.10, 5, False), ("reserve", 0.10, 20, False), ("thompson", 0.0, 5, False), ("thompson", 0.0, 20, False)],
}


# ---------------- small statistics ----------------
def wauc(score, wpos, wneg):
    """AUC of score with weighted positives and negatives (ties count one half)."""
    sp, sn = float(wpos.sum()), float(wneg.sum())
    if sp <= 0 or sn <= 0:
        return np.nan
    _, inv = np.unique(score, return_inverse=True)
    gp = np.bincount(inv, weights=wpos); gn = np.bincount(inv, weights=wneg)
    below = np.cumsum(gn) - gn
    return float((gp * (below + 0.5 * gn)).sum() / (sp * sn))


def spearman(a, b):
    if len(a) < 3:
        return np.nan
    ra = rankdata(a); rb = rankdata(b)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x); s = x.sum()
    if n == 0 or s <= 0:
        return np.nan
    return float((2 * (np.arange(1, n + 1) * x).sum() / (n * s)) - (n + 1) / n)


class LockSim(qs.StrictSim):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.eps_res = 0.10
        self.delay = 0
        self.queue = []
        self.sela = np.zeros((self.T, K), np.int32)      # selections since round 0 (warm-up included)
        self.selc = np.zeros((self.T, K), np.int32)      # selections since entry
        self.M = None
        self.grp = None

    # ---------- reserved slot at a general rate (random stream identical to reserve10 at eps = 0.1) ----------
    def _select(self, k, rq, req, elig, r, rng, cap_left):
        pol = self.policy if self.live else "standing"
        if pol != "reserve":
            return super()._select(k, rq, req, elig, r, rng, cap_left)
        L = min(self.L, len(elig))
        short = elig[np.argpartition(-r[elig, k], L - 1)[:L]]
        sc = np.maximum(r[short, k], 1e-300)
        choice = rng.choice(short, size=len(rq), p=sc / sc.sum())
        fr = elig[self.fresh(elig) & (self.mass[elig] > 0)]
        ex = np.nonzero(rng.random(len(rq)) < self.eps_res)[0]
        if len(fr) and len(ex):
            wm = self.mass[fr]
            if self.prof is not None:
                wts = wm[None, :] * np.exp(5.0 * (self.prof[req[rq[ex]]] @ self.prof[fr].T))
            else:
                wts = np.broadcast_to(wm, (len(ex), len(fr)))
            cw = wts.cumsum(1); cw /= cw[:, -1:]
            pick = (cw < rng.random(len(ex))[:, None]).sum(1).clip(0, len(fr) - 1)
            choice[ex] = fr[pick]
        return choice

    # ---------- true quality ----------
    def true_quality(self):
        people = np.nonzero(self.is_person & self.active & (self.coal < 0))[0]
        A = self.fit.shape[0]
        q = np.zeros((self.T, K))
        for k in range(K):
            wa = np.bincount(self.arch[people], weights=self.theta[people, k], minlength=A)
            fbar = (wa / wa.sum()) @ self.fit                 # expected fit per provider archetype
            q[:, k] = self.Q * self.skill[:, k] * fbar[self.arch]
        return q

    def go_live(self):
        self.qtrue = self.true_quality()
        self.el = {}
        for k in range(K):
            self.el[k] = np.nonzero(self.provider & self.active & self.claims[:, k])[0]
        nan = lambda *s: np.full(s, np.nan)
        self.M = dict(share20=nan(H, K), sp_true=nan(H, K), auc_true=nan(H, K), auc_log=nan(H, K),
                      n_sel_prov=nan(H, K), ck={c: {} for c in CHECK}, tops={}, ever20=np.zeros((self.T, K), bool))
        self.tl = 0
        self.live = True

    # ---------- one round ----------
    def step(self, R=None, record=False):
        rng = self.rng
        W = self.matrix(); r = self.standing(W)
        R = R or self.Wd["R"]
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
            eligs[k] = elig
            prov[rq] = self._select_capped(k, rq, req, elig, r, rng)
        ok = (prov >= 0) & (prov != req)
        req, prov, intent = req[ok], prov[ok], intent[ok]
        p = self.p_of(req, prov, intent)
        succ = rng.random(len(req)) < p
        np.add.at(self.hist, prov, 1)
        np.add.at(self.sela, (prov, intent), 1)
        if self.live:
            self.track(req, prov, intent, p, eligs)
            np.add.at(self.selc, (prov, intent), 1)
            self.track_round(prov, intent, succ, r)
        self.queue.append((self.t, req, prov, intent, succ))
        while self.queue and self.queue[0][0] + self.delay <= self.t:
            _, q_req, q_prov, q_int, q_succ = self.queue.pop(0)
            self._add_interactions(q_req, q_prov, q_succ)
            np.add.at(self.S_obs, (q_prov, q_int), q_succ.astype(float))
            np.add.at(self.F_obs, (q_prov, q_int), (~q_succ).astype(float))
        self.N_k += np.bincount(intent, minlength=K)
        if self.live:
            self.tl += 1
            if self.tl in self.M["ck"]:
                self.checkpoint(self.tl, r)
        self.t += 1

    def top20(self, r, k):
        el = self.el[k]
        L = min(self.L, len(el))
        return el[np.argpartition(-r[el, k], L - 1)[:L]]

    def track_round(self, prov, intent, succ, r):
        M = self.M; t = self.tl
        for k in range(K):
            el = self.el[k]
            if len(el) < 25:
                continue
            t20 = self.top20(r, k)
            M["ever20"][t20, k] = True
            if (t + 1) in TOPSET:
                M["tops"][(t + 1, k)] = t20.copy()
            m = intent == k
            rk = r[el, k]; q = self.qtrue[el, k]
            M["sp_true"][t, k] = spearman(rk, q)
            M["auc_true"][t, k] = wauc(rk, q, 1 - q)
            if m.any():
                pk = prov[m]
                M["share20"][t, k] = np.isin(pk, t20).mean()
                M["n_sel_prov"][t, k] = len(np.unique(pk))
                M["auc_log"][t, k] = wauc(r[pk, k], succ[m].astype(float), (~succ[m]).astype(float))

    def checkpoint(self, c, r):
        ck = self.M["ck"][c]
        keys = ("gini", "distinct", "n_elig", "n_log1", "n_log5", "sp_log1", "sp_log5", "sp_true_log1", "sp_true_log5",
                "auc_log_cum", "rate_log", "q_log", "q_all", "share20_cum")
        for key in keys:
            ck[key] = np.full(K, np.nan)
        for k in range(K):
            el = self.el[k]
            if len(el) < 25:
                continue
            sel = self.selc[el, k]
            S = self.S_obs[el, k]; F = self.F_obs[el, k]; n = S + F
            rk = r[el, k]; q = self.qtrue[el, k]
            ck["gini"][k] = gini(sel); ck["distinct"][k] = int((sel > 0).sum()); ck["n_elig"][k] = len(el)
            for thr, tag in ((1, "1"), (5, "5")):
                m = n >= thr
                ck["n_log" + tag][k] = int(m.sum())
                if m.sum() >= 5:
                    ck["sp_log" + tag][k] = spearman(rk[m], S[m] / n[m])
                    ck["sp_true_log" + tag][k] = spearman(rk[m], q[m])
            ck["auc_log_cum"][k] = wauc(rk, S, F)
            if n.sum() > 0:
                ck["rate_log"][k] = S.sum() / n.sum()
                ck["q_log"][k] = q[n >= 1].mean()
            ck["q_all"][k] = q.mean()
            ck["share20_cum"][k] = sel[self.M["ever20"][el, k]].sum() / max(sel.sum(), 1)

    # ---------- end-of-run summaries ----------
    def final(self, r):
        out = {}
        for key in ("n_better", "n_better_never", "n_better_never_all", "share_better", "q_med_top20", "n_elig",
                    "turn_1_H", "turn_10_H", "n_ever20", "q_mean_top20_entry", "q_mean_top20_end", "q_best"):
            out[key] = np.full(K, np.nan)
        for k in range(K):
            el = self.el[k]
            if len(el) < 25:
                continue
            q = self.qtrue[el, k]
            t20 = self.M["tops"].get((H, k), self.top20(r, k))
            inc = t20[~self.is_new[t20]]
            qmed = float(np.median(self.qtrue[inc, k])) if len(inc) else np.nan
            better = q > qmed
            out["q_med_top20"][k] = qmed; out["n_elig"][k] = len(el)
            out["n_better"][k] = int(better.sum()); out["share_better"][k] = float(better.mean())
            out["n_better_never"][k] = int((better & (self.selc[el, k] == 0)).sum())
            out["n_better_never_all"][k] = int((better & (self.sela[el, k] == 0)).sum())
            a = self.M["tops"].get((1, k)); b = self.M["tops"].get((10, k))
            if a is not None:
                out["turn_1_H"][k] = 1 - len(np.intersect1d(a, t20)) / len(t20)
                out["q_mean_top20_entry"][k] = float(self.qtrue[a, k].mean())
            if b is not None:
                out["turn_10_H"][k] = 1 - len(np.intersect1d(b, t20)) / len(t20)
            out["n_ever20"][k] = int(self.M["ever20"][el, k].sum())
            out["q_mean_top20_end"][k] = float(self.qtrue[t20, k].mean())
            out["q_best"][k] = float(q.max())
        return out

    # ---------- head-start randomisation ----------
    def head_start(self, seed):
        k = self.k_new
        rs = np.random.default_rng(7000 + seed)
        el = np.nonzero(self.provider & self.active & self.claims[:, k] & ~self.is_new)[0]
        q = self.true_quality()[:, k]
        t20 = el[np.argsort(-self.r[el, k])[:20]]
        qm = float(np.median(q[t20]))
        band = el[(np.abs(q[el] - qm) <= HEAD_BAND) & ~np.isin(el, t20)]
        n = min(HEAD_N, len(band) // len(HEAD_LEVELS) * len(HEAD_LEVELS))
        grp = rs.choice(band, size=n, replace=False) if n else np.zeros(0, int)
        lev = np.tile(np.arange(len(HEAD_LEVELS)), n // len(HEAD_LEVELS)); rs.shuffle(lev)
        people = np.nonzero(self.is_person & self.active & (self.coal < 0))[0]
        pw = self.theta[people, k]; pw = pw / pw.sum()
        rank0, _ = self.rank_in(grp, k)
        for j, l in zip(grp, lev):
            h = HEAD_LEVELS[l]
            if h == 0:
                continue
            rq = rs.choice(people, size=h, p=pw); rq = rq[rq != j]
            pj = np.full(len(rq), j)
            pr = self.p_of(rq, pj, np.full(len(rq), k))
            sc = rs.random(len(rq)) < pr
            self._add_interactions(rq, pj, sc)
            self.hist[j] += len(rq)
            self.S_obs[j, k] += sc.sum(); self.F_obs[j, k] += (~sc).sum()
        self.standing()
        rank1, _ = self.rank_in(grp, k)
        self.grp, self.grp_lev = grp, lev
        self.grp_info = dict(band_center=qm, band_size=int(len(band)), n=int(n), q_sd=float(q[grp].std()) if n else None,
                             hist0_median=float(np.median(self.hist[grp])) if n else None,
                             rank_before=[float(np.median(rank0[lev == l])) for l in range(len(HEAD_LEVELS))] if n else None,
                             rank_after=[float(np.median(rank1[lev == l])) for l in range(len(HEAD_LEVELS))] if n else None,
                             mass_mean=[float(self.mass[grp[lev == l]].mean()) for l in range(len(HEAD_LEVELS))] if n else None)


def rl(a, nd=4):
    a = np.asarray(a, float)
    return [None if not np.isfinite(x) else round(float(x), nd) for x in a.ravel()] if a.ndim == 1 else \
        [[None if not np.isfinite(x) else round(float(x), nd) for x in row] for row in a]


def nmean(a, axis):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(a, axis=axis)


def run_one(s, kind, seed, new, k, cfg, diag):
    pol, eps, delay, head = cfg
    t1 = time.time()
    s.policy = pol; s.eps_res = eps; s.delay = delay
    if head:
        s.head_start(seed)
    s.go_live()
    ranks = []; g_in = []; g_ck = sorted(set(c for c in (1, 2, 10, 50, 100, H) if c <= H))
    for t in range(H):
        s.step()
        rk, _ = s.rank_in(new, k)
        ranks.append(rk)
        if head and len(s.grp) and (t + 1) in g_ck:
            gr, _ = s.rank_in(s.grp, k)
            g_in.append([int((gr[s.grp_lev == l] <= 20).sum()) for l in range(len(HEAD_LEVELS))])
    ranks = np.array(ranks); best = ranks.min(1)
    hit = best <= 20
    M = s.M; Lg = np.array(s.log)
    fin = s.final(s.r)
    cks = sorted(M["ck"])
    ckk = {key: np.array([M["ck"][c][key] for c in cks]) for key in M["ck"][cks[0]]}
    out = dict(kind=kind, seed=seed, policy=pol, eps=eps, delay=delay, head=bool(head), k=k, cap=s.cap, horizon=H, **diag,
               ttt_top20=(int(np.argmax(hit)) + 1 if hit.any() else None), best_rank_end=int(best[-1]),
               best_rank=best.astype(int).tolist(),
               n_new_top20_end=int((ranks[-1] <= 20).sum()),
               n_sel=int(Lg[:, 0].sum()), regret=float(Lg[:, 1].sum()), p_sum=float(Lg[:, 2].sum()),
               vstar=float(Lg[:, 3].sum()), nc_attr=float(Lg[:, 4].sum()), nc_sel=int(Lg[:, 5].sum()), n_k=int(Lg[:, 6].sum()),
               regret_round=rl(Lg[:, 1], 2), n_sel_round=Lg[:, 0].astype(int).tolist(), nc_sel_round=Lg[:, 5].astype(int).tolist(),
               checkpoints=cks,
               series_k={key: rl(M[key][:, k]) for key in ("share20", "sp_true", "auc_true", "auc_log", "n_sel_prov")},
               series_all={key: rl(nmean(M[key], 1)) for key in ("share20", "sp_true", "auc_true", "auc_log", "n_sel_prov")},
               ck_k={key: rl(v[:, k]) for key, v in ckk.items()},
               ck_all={key: rl(nmean(v, 1)) for key, v in ckk.items()},
               final_k={key: (None if not np.isfinite(v[k]) else float(v[k])) for key, v in fin.items()},
               final_all={key: float(nmean(v, 0)) for key, v in fin.items()},
               final_sum={key: float(np.nansum(fin[key])) for key in ("n_better", "n_better_never", "n_better_never_all", "n_elig")},
               seconds=round(time.time() - t1, 1))
    if head:
        nl = len(HEAD_LEVELS)
        gsel = s.selc[s.grp, k] if len(s.grp) else np.zeros(0)
        gr, _ = s.rank_in(s.grp, k) if len(s.grp) else (np.zeros(0), 0)
        out["head"] = dict(levels=HEAD_LEVELS, info=s.grp_info, rounds=g_ck,
                           n_per_level=[int((s.grp_lev == l).sum()) for l in range(nl)] if len(s.grp) else [0] * nl,
                           in_top20=g_in,
                           sel_mean=[float(gsel[s.grp_lev == l].mean()) for l in range(nl)] if len(s.grp) else None,
                           sel_any=[int((gsel[s.grp_lev == l] > 0).sum()) for l in range(nl)] if len(s.grp) else None,
                           rank_end_median=[float(np.median(gr[s.grp_lev == l])) for l in range(nl)] if len(s.grp) else None)
    return out


def job(args):
    kind, seed, part = args
    fn = os.path.join(OUT, "parts", f"{kind}_{seed}_{part}.json")
    if os.path.exists(fn):
        return fn, 0.0
    t0 = time.time()
    Wd = qx.forest_world(seed, qx.lam()) if kind == "forest" else qx.playground_world(seed)
    Wd = dict(Wd); Wd["Q"] = qs.S_SCALE * np.asarray(Wd["Q"], float)
    cap = qs.CAP[kind]
    s = LockSim(Wd, "standing", cap, np.inf, rule="b", w=0.5, seed=seed, n_new=10, n_att=0, p_det=0.0, tau=3)
    k = int(np.random.default_rng(800 + seed).integers(K)); s.k_new = k
    for t in range(T0):
        s.step()
    el = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    bv = s.Q[el] * s.skill[el, k]
    b_max = float(bv.max()); q_new = min(qs.Q_CAP, b_max + 0.05); s.q_new = q_new
    new = s.add_newcomers(10, k, Q=q_new, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True
    s.standing()
    top20 = el[np.argsort(-s.r[el, k])[:20]]
    diag = dict(b_max=b_max, q_new=q_new, n_elig_incumbents=int(len(el)),
                n_fresh_pool=int((s.fresh(np.r_[el, new]) & (s.mass[np.r_[el, new]] > 0)).sum()),
                top20_hist_median=float(np.median(s.hist[top20])),
                top20_q_median=float(np.median(bv[np.isin(el, top20)])),
                n_incumbents_better_than_top20_median=int((bv > np.median(bv[np.isin(el, top20)])).sum()))
    t_entry = time.time() - t0
    res = []
    cfgs = PART_CFG[part]
    for i, cfg in enumerate(cfgs):
        sv = copy.deepcopy(s) if i < len(cfgs) - 1 else s
        r = run_one(sv, kind, seed, new, k, cfg, diag)
        r["seconds_entry"] = round(t_entry, 1)
        res.append(r)
        del sv
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, default=float)
    os.replace(tmp, fn)
    return fn, time.time() - t0


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    worlds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["forest", "playground"]
    jobs = [(kd, sd, pt) for pt in PARTS for kd in worlds for sd in SEEDS]
    nproc = int(os.environ.get("NPROC", 4))
    with Pool(nproc) as p:
        for fn, sec in p.imap_unordered(job, jobs, chunksize=1):
            print(os.path.basename(fn), round(sec, 1), "s; elapsed", round(time.time() - t0, 1), flush=True)
    with open(os.path.join(OUT, "runtime.json"), "a") as f:
        f.write(json.dumps(dict(parts=PARTS, worlds=worlds, seeds=SEEDS, horizon=H, nproc=nproc,
                                wall_seconds=round(time.time() - t0, 1))) + "\n")
    print("lockin done", round(time.time() - t0, 1), "s, nproc", nproc)
