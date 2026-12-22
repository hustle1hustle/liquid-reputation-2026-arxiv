"""Q3 cold start, redesigned with strictly better newcomers (added 2026-11-04).

Reviewer point: in Q3 the newcomers have Q = 0.95 while about a hundred eligible incumbents already reach that quality,
and a newcomer leaves the fresh pool after 5 interactions, so "the newcomer rarely surfaces" may be built into the
design. This script reruns the Q3 setting with these changes (everything else as in q3_exposure.py: same worlds, seeds,
intent draw, 10 newcomers at round 10 with one claim, mass 1.2, invited by a random person; rule b, w = 0.5).

Success model (what "quality" means here). The success probability of provider j for requester i in intent k is
    p_ij = s * Q_j * skill_jk * fit(a_i, a_j)          for incumbents, s = 0.9
    p_ij = q_new                                         for the 10 newcomers, for every requester
In the unscaled model (s = 1) the best eligible incumbent already has Q * skill between 0.992 and 0.999, so no newcomer
can be better by a stated margin below 1. The uniform scale s = 0.9 applies to every incumbent from round 0 (seeded
history included); it leaves every comparison between incumbents unchanged and makes room for the gap.
    b_max = max over eligible incumbents in the newcomers' intent of s * Q_j * skill_jk, at entry (the best incumbent's
            success probability with its best possible fit, fit = 1)
    q_new = min(0.99, b_max + delta), delta = 0.05
The newcomers get a fit of 1 with every requester (a new archetype index whose fit row and column are 1), so for every
request a newcomer beats every incumbent by at least q_new - b_max (= delta unless the cap binds; realised gap is
reported per seed).

Incumbent history scale f in {0.1, 1} (0.3 dropped for runtime). At newcomer entry (start of round 10, after 10 common warm-up rounds), the
incumbents' accumulated attested record is thinned binomially with keep probability f: every attested edge weight
(success count requester -> provider, seeded history plus warm-up) and the per-(provider, intent) success and failure
counts that the bandit policies use. The activity count that defines the incumbents' fresh status (fewer than 5
interactions) is not scaled, so the exploration pool is the same across f and the sweep moves only the evidence
barrier. Thinning uses its own random stream, so all policies share the same state at entry for a given seed.

Fresh-pool exit threshold X in {5, inf}. Incumbents are fresh while they have fewer than 5 interactions (unchanged).
A newcomer is fresh while it has fewer than X interactions since entry; X = 5 is the old design, X = inf means the
newcomers keep their exploration status (and the optimistic bandit prior) for the whole horizon.

Capacity. Every provider serves at most c selections per round in each intent (c = 25 in the forest, R = 3,000
requests per round; c = 9 in the playground, R = 1,000; about 15 providers' worth of capacity for an average
intent-round). The cap applies to every policy and to the oracle: requests that overflow a full provider are re-drawn
by the same policy among providers with capacity left. So the capacity-capped oracle is attainable by a policy and
regret against it is meaningful. Rounds 0-9 (warm-up) use the standing policy for every run.

Policies (all on the same candidate set: active providers that claim the intent; switched on at entry):
  standing      top L = 20 by standing, chosen proportional to standing
  eps05_paid    standing; with prob 0.05 uniform over fresh providers with mass >= 1 (a paid proof)
  thompson      Beta posterior per (provider, intent), n0 = 4, prior mean 0.2 + 0.7 * standing percentile, optimistic
                0.9 for fresh providers; batched (32 posterior draws per intent-round)
  ucb           same posterior mean plus sqrt(ln(N_k + 1) / (n + n0)), virtual counts within a round
  reserve10     10% of selections to fresh providers (mass > 0), weight = verified mass (forest),
                mass * exp(5 cos(profile)) (playground)
  spectral_ucb  SpectralUCB (Valko et al. 2014): features = the k = 50 eigenvectors of the normalised Laplacian of the
                agent graph at entry with the smallest eigenvalues (seed edges, delegation, newcomer invites, attested
                interaction edges after thinning; weights symmetrised); per intent a ridge model with prior precision
                Lambda + lambda I (Lambda = those eigenvalues, lambda = 0.01), warm-started with the (thinned) counts;
                index x' theta + c ||x||_{V^-1}, c = 1; the chosen arm's width shrinks by Sherman-Morrison within a round
  spectral_ts   spectral Thompson sampling (Kocak et al. 2014): same model, theta ~ N(theta_hat, v^2 V^-1), v = 1,
                32 draws per intent-round
  oracle_cap    capacity-capped oracle: greedy assignment of the round's requests to the highest true p_ij subject to
                the cap (exact in the forest, where p depends on the provider only; greedy over archetype groups in the
                playground, where it is a slight underestimate of the capped optimum: the oracle policy's own
                measured regret against it is reported). Reads latent quality no policy observes.

Regret (per round, all intents): value of the capacity-capped oracle assignment on the round's realised requests minus
the expected value of the policy's choices (sum of p). Newcomer-attributable regret (newcomers' intent): the oracle
routes N_nc = min(requests, 10 c) of the intent's requests to newcomers (they are best for every request); if the
policy gave newcomers m < N_nc of them, the attributable part is the sum of (q_new - p) over the N_nc - m
non-newcomer selections with the highest p (a lower bound: the most favourable matching for the policy).

Whitewashers, delta = 0.01, f = 0.3 and X = 20 are skipped (runtime); X = 5 is run at f = 1 for eps 0.05
paid-gated, Thompson and the reserved slot only. 10 seeds, both seed worlds, horizon 200 rounds after entry. Aggregates only; no
ids are written. Pool size os.cpu_count() unless NPROC is set; numeric libraries pinned to one thread.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, time, sys, copy
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q3_exposure as qx
from common import K, dump
from sim import Sim

T0 = 10
H = int(os.environ.get("Q3S_HORIZON", 200))
H_SHORT = 40
SEEDS = list(range(int(os.environ.get("Q3S_SEEDS", 10))))
S_SCALE = 0.9
Q_CAP = 0.99
N0 = 4.0
CAP = {"forest": 25, "playground": 9}
KSPEC, LAM_RIDGE, C_SUCB, V_STS = 50, 0.01, 1.0, 1.0
POLICIES = ["standing", "eps05_paid", "thompson", "ucb", "reserve10", "spectral_ucb", "spectral_ts", "oracle_cap"]
EXIT_DEP = ("eps05_paid", "thompson", "ucb", "reserve10")    # policies that use the fresh pool

# ---- R4 options (added 2026-11-04); every default reproduces the runs above exactly ----
# Q3S_PRIOR       optimistic prior mean of fresh providers for Thompson and UCB (default 0.9)
# Q3S_TS_PRIOR    "default" (n0 = 4 pseudo-counts around the standing/fresh prior mean) or "beta11" (Thompson only:
#                 Beta(1 + successes, 1 + failures) for every provider, no standing or freshness information)
# Q3S_CONFIGS     "paper" (default, configs() below), "prior" (thompson + ucb, f = 1, X = inf),
#                 "spectral" (spectral policies, f in {0.1, 1}, X = inf), "thompson" (thompson only, f = 1, X = inf)
# Q3S_SPEC_POINTS spectral grid as "policy:lambda:c" items joined by ","; each runs from one deep-copied entry
#                 state with ridge lambda and width c (c is the UCB width and the Thompson scale v). Default: both
#                 spectral policies at lambda = 0.01, c = 1.
# Q3S_SEED_LIST   explicit seeds "100,101,102" (overrides Q3S_SEEDS)
PRIOR_FRESH = float(os.environ.get("Q3S_PRIOR", 0.9))
TS_PRIOR = os.environ.get("Q3S_TS_PRIOR", "default")
CONFIG_SET = os.environ.get("Q3S_CONFIGS", "paper")
_pts = os.environ.get("Q3S_SPEC_POINTS", "")
SPEC_POINTS = ([(a, float(b), float(c)) for a, b, c in (x.split(":") for x in _pts.split(","))] if _pts
               else [("spectral_ucb", LAM_RIDGE, C_SUCB), ("spectral_ts", LAM_RIDGE, V_STS)])
if os.environ.get("Q3S_SEED_LIST"):
    SEEDS = [int(x) for x in os.environ["Q3S_SEED_LIST"].split(",")]
R4_OPTS = (PRIOR_FRESH != 0.9 or TS_PRIOR != "default" or CONFIG_SET != "paper" or bool(_pts))


class StrictSim(Sim):
    def __init__(self, world, policy, cap, exit_thr, **kw):
        super().__init__(world, eps=0.0, **kw)
        self.policy, self.cap, self.exit = policy, cap, exit_thr
        self.S_obs = np.zeros((self.T, K)); self.F_obs = np.zeros((self.T, K)); self.N_k = np.zeros(K)
        A = self.fit.shape[0]
        F = np.ones((A + 1, A + 1)); F[:A, :A] = self.fit
        self.fit = F; self.A_new = A
        self.is_new = np.zeros(self.T, bool)
        self.live = False
        self.used = np.zeros(self.T, int)
        self.k_new = None; self.q_new = None
        self.log = []
        self.lam_r, self.c_ucb, self.v_ts = LAM_RIDGE, C_SUCB, V_STS

    # ---------- fresh pool ----------
    def fresh(self, elig):
        h = self.hist[elig]
        return np.where(self.is_new[elig], h < self.exit, h < 5)

    # ---------- spectral basis ----------
    def build_spectral(self, seed):
        src = np.concatenate(self.s_src + [self.ekeys // self.T]); dst = np.concatenate(self.s_dst + [self.ekeys % self.T])
        wt = np.concatenate(self.s_wt + [self.ew])
        m = self.active[src] & self.active[dst] & (src != dst)
        Aj = sp.coo_matrix((wt[m], (src[m], dst[m])), shape=(self.T, self.T)).tocsr()
        Aj = (Aj + Aj.T).tocsr()
        d = np.asarray(Aj.sum(1)).ravel()
        di = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.0)
        S = sp.diags(di) @ Aj @ sp.diags(di)
        v0 = np.random.default_rng(9000 + seed).random(self.T)
        vals, vecs = eigsh(S, k=KSPEC, which="LA", tol=1e-4, v0=v0, maxiter=20000)
        o = np.argsort(-vals)
        self.U = vecs[:, o]; self.lamL = np.clip(1 - vals[o], 0, None)
        self.ridge_init()

    def ridge_init(self):
        LAM_RIDGE = self.lam_r
        self.V = []; self.b = []
        for k in range(K):
            n = self.S_obs[:, k] + self.F_obs[:, k]
            nz = np.nonzero(n)[0]
            X = self.U[nz]
            self.V.append(np.diag(self.lamL + LAM_RIDGE) + (X * n[nz, None]).T @ X)
            self.b.append(X.T @ self.S_obs[nz, k])

    # ---------- policies ----------
    def _prior_mean(self, elig, k, r):
        o = np.argsort(np.argsort(r[elig, k], kind="stable"), kind="stable")
        mu = 0.2 + 0.7 * o / max(len(elig) - 1, 1)
        mu[self.fresh(elig)] = PRIOR_FRESH
        return mu

    def _oracle_assign(self, req_sub, elig, k, cap_left):
        """Greedy capped assignment; returns provider per request (-1 if none) and the value per request."""
        base = self.Q[elig] * self.skill[elig, k]
        out = -np.ones(len(req_sub), int); val = np.zeros(len(req_sub))
        ar = self.arch[req_sub]
        groups = {a: list(np.nonzero(ar == a)[0]) for a in np.unique(ar)}
        cand = []
        for a, rows in groups.items():
            v = base * self.fit[a, self.arch[elig]]
            need = len(rows)
            top = np.argpartition(-v, min(need, len(v) - 1))[:need + 1] if len(v) > need + 1 else np.arange(len(v))
            cand += [(v[t], a, t) for t in top]
        cand.sort(key=lambda z: -z[0])
        cl = cap_left.copy()
        ptr = {a: 0 for a in groups}
        for v, a, t in cand:
            rows = groups[a]
            if ptr[a] >= len(rows) or cl[t] <= 0:
                continue
            n = min(cl[t], len(rows) - ptr[a])
            idx = rows[ptr[a]:ptr[a] + n]
            out[idx] = elig[t]; val[idx] = v; cl[t] -= n; ptr[a] += n
        return out, val

    def _select(self, k, rq, req, elig, r, rng, cap_left):
        pol = self.policy if self.live else "standing"
        if pol == "oracle_cap":
            out, _ = self._oracle_assign(req[rq], elig, k, cap_left)
            return out
        if pol in ("thompson", "ucb"):
            mu = self._prior_mean(elig, k, r)
            a = mu * N0 + self.S_obs[elig, k]; b = (1 - mu) * N0 + self.F_obs[elig, k]
            if pol == "thompson" and TS_PRIOR == "beta11":
                a = 1.0 + self.S_obs[elig, k]; b = 1.0 + self.F_obs[elig, k]
            if pol == "thompson":
                B = min(32, len(rq))
                smp = rng.beta(a[None, :], b[None, :], size=(B, len(elig)))
                win = elig[smp.argmax(1)]
                return win[rng.integers(0, B, size=len(rq))]
            n = self.S_obs[elig, k] + self.F_obs[elig, k]
            mean = a / (a + b); lnN = np.log(self.N_k[k] + 1.0); vn = n.copy()
            idx = mean + np.sqrt(lnN / (vn + N0))
            cl = cap_left.copy(); out = -np.ones(len(rq), int)
            for t_ in range(len(rq)):
                j = int(np.argmax(idx))
                if cl[j] <= 0:
                    break
                out[t_] = elig[j]; cl[j] -= 1
                vn[j] += 1; idx[j] = mean[j] + np.sqrt(lnN / (vn[j] + N0)) if cl[j] > 0 else -np.inf
            return out
        if pol in ("spectral_ucb", "spectral_ts"):
            Vi = np.linalg.inv(self.V[k]); th = Vi @ self.b[k]
            X = self.U[elig]
            if pol == "spectral_ts":
                B = min(32, len(rq))
                Lc = np.linalg.cholesky(Vi + 1e-12 * np.eye(KSPEC))
                ths = th[:, None] + self.v_ts * Lc @ rng.standard_normal((KSPEC, B))
                win = elig[(X @ ths).argmax(0)]
                return win[rng.integers(0, B, size=len(rq))]
            est = X @ th
            w = np.sqrt(np.maximum(((X @ Vi) * X).sum(1), 0))
            idx = est + self.c_ucb * w
            cl = cap_left.copy(); out = -np.ones(len(rq), int)
            for t_ in range(len(rq)):
                j = int(np.argmax(idx))
                if cl[j] <= 0:
                    break
                out[t_] = elig[j]; cl[j] -= 1
                w[j] = w[j] / np.sqrt(1 + w[j] ** 2); idx[j] = est[j] + self.c_ucb * w[j] if cl[j] > 0 else -np.inf
            return out
        L = min(self.L, len(elig))
        short = elig[np.argpartition(-r[elig, k], L - 1)[:L]]
        sc = np.maximum(r[short, k], 1e-300)
        choice = rng.choice(short, size=len(rq), p=sc / sc.sum())
        if pol == "eps05_paid":
            fr = elig[self.fresh(elig) & (self.mass[elig] >= 1.0)]
            ex = rng.random(len(rq)) < 0.05
            if len(fr) and ex.any():
                choice[ex] = rng.choice(fr, size=ex.sum())
        elif pol == "reserve10":
            fr = elig[self.fresh(elig) & (self.mass[elig] > 0)]
            ex = np.nonzero(rng.random(len(rq)) < 0.10)[0]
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

    def _select_capped(self, k, rq, req, elig, r, rng):
        out = -np.ones(len(rq), int)
        pend = np.arange(len(rq)); avail = elig
        for _ in range(60):
            if len(pend) == 0 or len(avail) == 0:
                break
            ch = self._select(k, rq[pend], req, avail, r, rng, self.cap - self.used[avail])
            ok = ch >= 0
            # keep the first (cap - used) occurrences of each provider, in request order
            o = np.argsort(np.where(ok, ch, -1), kind="stable")
            chs = np.where(ok, ch, -1)[o]
            first = np.r_[True, chs[1:] != chs[:-1]]
            start = np.maximum.accumulate(np.where(first, np.arange(len(chs)), 0))
            rank = np.arange(len(chs)) - start
            keep_s = (chs >= 0) & (rank < self.cap - self.used[np.maximum(chs, 0)])
            keep = np.zeros(len(pend), bool); keep[o] = keep_s
            out[pend[keep]] = ch[keep]
            np.add.at(self.used, ch[keep], 1)
            pend = pend[~keep]
            avail = elig[self.used[elig] < self.cap]
        self.used[elig] = 0
        return out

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
        self._add_interactions(req, prov, succ)
        np.add.at(self.hist, prov, 1)
        if self.live:
            self.track(req, prov, intent, p, eligs)
        np.add.at(self.S_obs, (prov, intent), succ.astype(float))
        np.add.at(self.F_obs, (prov, intent), (~succ).astype(float))
        self.N_k += np.bincount(intent, minlength=K)
        if self.live and self.policy.startswith("spectral"):
            for k in np.unique(intent):
                m = intent == k
                X = self.U[prov[m]]
                self.V[k] += X.T @ X; self.b[k] += X.T @ succ[m].astype(float)
        self.t += 1

    def p_of(self, req, prov, intent):
        return self.Q[prov] * self.skill[prov, intent] * self.fit[self.arch[req], self.arch[prov]]

    def track(self, req, prov, intent, p, eligs):
        vstar = 0.0; nc_attr = 0.0; nc_sel = 0; n_k = 0
        zero = np.zeros(self.T, int)
        for k in np.unique(intent):
            m = intent == k
            elig = eligs[k]
            o, val = self._oracle_assign(req[m], elig, k, np.full(len(elig), self.cap))
            vstar += val.sum()
            if k == self.k_new:
                newm = self.is_new[prov[m]]
                N_nc = int(self.is_new[o[o >= 0]].sum()); mm = int(newm.sum())
                pk = np.sort(p[m][~newm])[::-1]
                g = N_nc - mm
                if g > 0:
                    nc_attr = float((self.q_new - pk[:g]).sum())
                nc_sel = mm; n_k = int(m.sum())
        self.log.append([len(req), float(vstar - p.sum()), float(p.sum()), float(vstar), nc_attr, nc_sel, n_k])


def job(args):
    """One (world, seed, policy, f, X) run. policy "spectral_both" runs SpectralUCB and spectral Thompson from one
    deep-copied entry state (same warm-up, same eigenbasis, same random state at entry) and returns both runs."""
    kind, seed, policy, hscale, exit_thr = args
    t0 = time.time()
    Wd = qx.forest_world(seed, qx.lam()) if kind == "forest" else qx.playground_world(seed)
    Wd = dict(Wd); Wd["Q"] = S_SCALE * np.asarray(Wd["Q"], float)
    cap = CAP[kind]
    s = StrictSim(Wd, policy, cap, exit_thr, rule="b", w=0.5, seed=seed, n_new=10, n_att=0, p_det=0.0, tau=3)
    k = int(np.random.default_rng(800 + seed).integers(K)); s.k_new = k
    for t in range(T0):
        s.step()
    if hscale < 1:
        rs = np.random.default_rng(5000 + seed)
        s.ew = rs.binomial(np.rint(s.ew).astype(np.int64), hscale).astype(float)
        keep = s.ew > 0; s.ekeys, s.ew = s.ekeys[keep], s.ew[keep]
        s.S_obs = rs.binomial(s.S_obs.astype(np.int64), hscale).astype(float)
        s.F_obs = rs.binomial(s.F_obs.astype(np.int64), hscale).astype(float)
    el = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    bv = s.Q[el] * s.skill[el, k]
    b_max = float(bv.max()); q_new = min(Q_CAP, b_max + 0.05); s.q_new = q_new
    new = s.add_newcomers(10, k, Q=q_new, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True
    s.standing()
    top20 = el[np.argsort(-s.r[el, k])[:20]]
    tgt = s.ekeys % s.T
    diag = dict(b_max=b_max, q_new=q_new, gap=q_new - b_max, n_elig_incumbents=int(len(el)),
                n_incumbents_ge_bmax_minus_005=int((bv >= b_max - 0.05).sum()),
                top20_attested_weight_median=float(np.median([s.ew[tgt == j].sum() for j in top20])),
                top20_hist_median=float(np.median(s.hist[top20])))
    pols = [policy]
    if policy == "spectral_both":
        ts = time.time(); s.build_spectral(seed)
        nn = np.linalg.norm(s.U[new], axis=1); ni = np.linalg.norm(s.U[el], axis=1)
        diag.update(spectral_seconds=round(time.time() - ts, 1),
                    newcomer_feature_norm_median=float(np.median(nn)),
                    incumbent_feature_norm_median=float(np.median(ni)),
                    top20_feature_norm_median=float(np.median(np.linalg.norm(s.U[top20], axis=1))))
        pols = [p_ for p_, _, _ in SPEC_POINTS]
    t_entry = time.time() - t0
    out = []
    for ip, pol in enumerate(pols):
        t1 = time.time()
        sv = copy.deepcopy(s) if len(pols) > 1 else s
        if policy == "spectral_both":
            _, lam_, c_ = SPEC_POINTS[ip]
            if lam_ != sv.lam_r:
                sv.lam_r = lam_; sv.ridge_init()
            sv.c_ucb = sv.v_ts = c_
        sv.policy = pol; sv.live = True
        ranks = []
        for t in range(H):
            sv.step()
            rk, _ = sv.rank_in(new, k)
            ranks.append(rk)
        ranks = np.array(ranks); best = ranks.min(1)

        def first_hit(Hh):
            h = best[:Hh] <= 20
            return int(np.argmax(h)) + 1 if h.any() else None
        Lg = np.array(sv.log)
        out.append(dict(kind=kind, seed=seed, policy=pol, hscale=hscale, exit=("inf" if exit_thr == np.inf else int(exit_thr)),
                        k=k, cap=cap, **diag,
                        ttt_top20={str(H_SHORT): first_hit(H_SHORT), str(H): first_hit(H)},
                        best_rank_end={str(H_SHORT): int(best[H_SHORT - 1]), str(H): int(best[-1])},
                        share_newcomers_top20_end=float((ranks[-1] <= 20).mean()),
                        n_sel=Lg[:, 0].astype(int).tolist(), regret=Lg[:, 1].tolist(), p_sum=Lg[:, 2].tolist(),
                        vstar=Lg[:, 3].tolist(), nc_attr=Lg[:, 4].tolist(), nc_sel=Lg[:, 5].astype(int).tolist(),
                        n_k=Lg[:, 6].astype(int).tolist(), seconds=round(t_entry + time.time() - t1, 1)))
        if R4_OPTS:
            out[-1].update(prior_fresh=PRIOR_FRESH, ts_prior=TS_PRIOR, spec_lambda=sv.lam_r,
                           spec_c=(sv.c_ucb if pol == "spectral_ucb" else sv.v_ts))
    return out


def configs():
    if CONFIG_SET == "prior":
        return [("thompson", 1.0, np.inf), ("ucb", 1.0, np.inf)]
    if CONFIG_SET == "thompson":
        return [("thompson", 1.0, np.inf)]
    if CONFIG_SET == "spectral":
        return [("spectral_both", 0.1, np.inf), ("spectral_both", 1.0, np.inf)]
    if CONFIG_SET == "spectral_f1":
        return [("spectral_both", 1.0, np.inf)]
    return configs_paper()


def configs_paper():
    """delta = 0.05 throughout. History sweep f in {0.1, 1} at X = inf for every policy; X = 5 (old design) at f = 1 for
    eps 0.05 paid-gated, Thompson and the reserved slot; oracle once (it reads neither history nor the fresh pool).
    Dropped for runtime: delta = 0.01, f = 0.3, X = 20, UCB at X = 5, whitewashers."""
    out = []
    for f in (0.1, 1.0):
        for pol in ("standing", "eps05_paid", "thompson", "ucb", "reserve10", "spectral_both"):
            out.append((pol, f, np.inf))
    for pol in ("eps05_paid", "thompson", "reserve10"):
        out.append((pol, 1.0, 5))
    out.append(("oracle_cap", 1.0, np.inf))
    return out


if __name__ == "__main__":
    t0 = time.time()
    worlds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["forest", "playground"]
    jobs = [(kd, sd) + c for kd in worlds for sd in SEEDS for c in configs()]
    jobs.sort(key=lambda j: (j[0] != "forest", j[2] != "spectral_both"))
    nproc = int(os.environ.get("NPROC", os.cpu_count() or 2))
    with Pool(nproc) as p:
        res = [r for rr in p.imap_unordered(job, jobs, chunksize=1) for r in rr]
    dump(os.environ.get("Q3S_OUT", "raw_q3_strict.json"),
         {"label_forest": "simulation seeded by real data", "label_playground": "SYNTHETIC", "horizon": H,
          "seeds": SEEDS, "policies": POLICIES, "delta": 0.05, "s_scale": S_SCALE, "q_cap": Q_CAP, "cap": CAP,
          "nproc": nproc, "runs": res, "seconds": round(time.time() - t0, 1)})
    print("q3_strict done", round(time.time() - t0, 1), "s, nproc", nproc)
