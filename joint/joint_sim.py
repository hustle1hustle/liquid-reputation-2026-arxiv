"""Joint R1 x R2 x R3 simulator (Valko brief §9.2). SIMULATED: forest world = simulation seeded by real data.

One system, three switches on the same ranker, candidate pool, cost model and detection process
(design: revision-2026-12-02/JOINT-DESIGN.md):
  R1  seed admission on standing: a principal's facts seed standing only if its total fact mass >= 2
      (sub-agents and a ring identity's merged sub-agent node inherit the gate). Changes the seed vector only.
  R2  person-bound identity per context plus a graph-computed funder mark: when a caught identity's revocation
      takes effect, every person whose facts supply a share >= theta of its standing in the context is marked
      (ineligible as provider in that context, facts not presented there). Off: identity-scope revocation.
  R3  arrival-aware Thompson sampling (StrictSim "thompson"; arrival label = registered at or after entry).
      Off: the standing policy.

Run A options (2026-12-04, revision-2026-12-04/PLAN.md changes 1-3; every default reproduces the stored runs exactly):
  rdelay   repeat-deal feedback window r (rounds). A served counterparty returns to the same provider in its intent
           iff the deal succeeded (same coupled uniform usucc, so P(return) = honest success probability, 0 after a
           fraud); the return is an observation, not an extra request. With r > 0 the learner's counts (S_obs, F_obs)
           and the attested interaction edge are applied only after the window (end of round t + r); r = 0 is the
           stored code path. Detection stays the separate udet draw.
  h_rec    per (provider, intent) record of repeat deals with independent counterparties (requester is not the
           provider's owner and holds no funding / delegation / attack edge to the provider or its owner); a ring's
           own requests cannot occur (requesters are honest persons). Bookkeeping only unless ranker == "rd".
  ranker "rd"  repeat-deal-seeded standing: seed vector = h_rec per context (facts seed nothing, so the ring's
           least-cost purchase buys nothing and it enters with its attack edges only).
  logs     per newcomer deals and repeat deals per 20-round bin; for honest providers claiming k, deals in k per
           20-round bin grouped by the record bucket h at the bin's start (aggregates only).

Reuses, without editing, the harness in ../rep-bench: core.Sim, core.q3_strict.StrictSim (capacity, selection
code, capped oracle, newcomer cohort) and attack_profit.sim_profit.MSim (hub ring, planner, bundles, slot
replacement), whose methods are borrowed below. Never writes a user id: nodes are integer indices.
"""
import os, sys, copy
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
RB = os.environ.get("REP_BENCH", os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "rep-bench")))
for _p in (os.path.join(RB, "attack_profit"), os.path.join(RB, "core")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
from common import ALPHA, K, ppr
from q3_strict import StrictSim, S_SCALE, Q_CAP, CAP
from sim_profit import MSim, BUNDLES, MULT

T0 = 10                 # entry round (after the common warm-up)
M_RING, G_RING, TARGET = 10, 10, 3
R1_TAU = 2.0            # R1 admission threshold on a principal's total fact mass
THETA = 0.05            # R2 mark threshold (applied)
THETA_REC = (0.01, 0.05, 0.10)   # thresholds recorded at every marking event
P_DET = 0.1
X_FRAUD = 10.0          # value of one fraud = c = 10 price units
S_SUB = 200             # arrivals-included subsample size (manyarm "sub_ts_s200_new")
NF_EV = 30              # funders of the threshold-evasion ring (equal small bundles: each share well below 0.05)
R3_POL = {0: "standing", 1: "thompson", 2: "sub_ts"}


class JointSim(StrictSim):
    def __init__(self, world, seed, n_att=6000):
        super().__init__(world, "standing", CAP["forest"] if world.get("kind") == "forest" else CAP["playground"],
                         np.inf, rule="b", w=0.5, seed=seed, n_new=10, n_att=n_att, p_det=0.0, tau=0)
        T, N, S = self.T, self.N, self.S
        self.seed = seed
        # MSim attributes used by the borrowed ring methods
        self.next_att = self.att0; self.rings = []; self.is_member = np.zeros(T, bool)
        self.rawq = np.ones(T); self.admit = np.ones(T, bool); self.target_of = {}
        # fact owner of every node: principals own themselves, honest sub-agents their principal,
        # a ring identity's merged sub-agent node the ring identity (set when the slot is filled)
        par = np.asarray(self.s_src[1], int)
        own = par.copy()
        for _ in range(12):
            hi = own >= N
            if not hi.any():
                break
            own[hi] = par[own[hi] - N]
        self.owner = np.arange(T); self.owner[N:N + S] = own
        self.marked = np.zeros((T, K), bool)
        self.slot_of = {}
        # switches and process parameters
        self.r1 = False; self.r2 = False; self.mark_theta = THETA; self.p_det = P_DET; self.tau = 2
        # streams: exogenous (keyed by seed and round, created in step), policy, attacker/setup
        self.prng = np.random.default_rng([seed, 99])
        self.rng = np.random.default_rng([seed, 55])
        self.k_new = None; self.new = None
        self.lg = None
        self.ranker = "standing"            # or "tr": TrustRank with open seeds (MSim tr_open), R1 = tau_open 1 -> 2
        self.ae = np.zeros(T, bool)         # honest persons holding an attack edge into a ring identity
        self.sub_inc = None
        self.nfr = np.zeros(T)              # frauds taken by each identity
        # Run A (defaults leave every stored trajectory unchanged)
        self.rdelay = 0                     # repeat-deal feedback window r
        self.fb_queue = []                  # (due round, req, prov, intent, return) awaiting the window
        self.h_rec = np.zeros((T, K))       # repeat deals with independent counterparties, per (provider, intent)
        self.n_ret = np.zeros(T)            # repeat deals, all counterparties
        self._nbr_n = 0; self._nbr_keys = np.zeros(0, np.int64)
        self._wh = None
        # Run D3 (PREREG-2026-12-04 Run D): sensitivity flags; None / S_SUB keep the stored code path
        self.prior_fresh = None             # arrival prior mean of fresh providers (None: q3_strict PRIOR_FRESH = 0.9)
        self.s_sub = S_SUB                  # arrivals-included subsample size

    # ---------------- seeds, eligibility ----------------
    def tau_open(self):
        return R1_TAU if self.r1 else 1.0

    def seed_vec(self):
        if self.ranker == "rd":     # repeat-deal-seeded standing (Run A change 2)
            return self.h_rec * self.active[:, None] * ~self.marked[self.owner]
        if self.ranker == "tr":     # TrustRank, open seeds: indicator of a person (or ring identity) holding mass >= tau_open
            q = ((self.mass >= self.tau_open() - 1e-9) & (self.is_person | self.is_member) & self.active).astype(float)
            return q[:, None] * ~self.marked[self.owner]
        m = self.mass * self.active
        if self.r1:
            m = m * (self.mass[self.owner] >= R1_TAU - 1e-9)
        return m[:, None] * self.claims * ~self.marked[self.owner]

    def standing(self, W=None):
        W = self.matrix() if W is None else W
        self.r = ppr(W, self.seed_vec(), r0=self.r, tol=1e-5, maxit=60)
        return self.r

    def elig(self, k):
        return np.nonzero(self.provider & self.active & self.claims[:, k] & ~self.marked[:, k])[0]

    def honest_elig(self, k):
        return np.nonzero(self.provider & self.active & self.claims[:, k] & (self.coal < 0) & ~self.marked[:, k])[0]

    # ---------------- ring (A2/A5 hub ring, MSim methods) ----------------
    def _register(self, r, slots=None):
        for j in (range(r["m"]) if slots is None else slots):
            a, b = int(r["mem"][j]), int(r["spn"][j])
            self.owner[b] = a; self.is_new[a] = True; self.slot_of[a] = (r["id"], j)
            if r.get("clean") and j != 0:
                self.provider[a] = False            # evasion ring: funders do not serve
        src = np.asarray(self.s_src[-1], int); dst = np.asarray(self.s_dst[-1], int)
        mm = (src < self.N) & (self.coal[dst] >= 0)
        self.ae[src[mm]] = True

    def enter_ring(self, k, kind="ring", target=TARGET):
        """kind 'ring': A2/A5 hub ring, least-cost purchase to `target` (ladder down to 20) under the ranker in force.
        'zero': ten identities that buy nothing and have no attack edges (rely on the arrival label only).
        'evasion': a hub plus NF_EV non-serving funders that each buy the cheapest seed-bearing bundle, so that no
        funder's share of the hub's standing reaches theta = 0.05; g = 10 attack edges to the funders."""
        ww = int(kind.split("_ww")[1]) if "_ww" in kind else None     # voluntary re-registration after ww frauds
        kind = kind.split("_ww")[0]
        m = {"ring": M_RING, "zero": M_RING, "evasion": 1 + NF_EV}[kind]
        r = self.add_ring(k, m, 0 if kind == "zero" else G_RING, tag=0, p_det=self.p_det, tau=self.tau, scope="member",
                          reenter=True, topo="star")
        r.update(persons=m, events=[], frauds=0, kind=kind, clean=(kind == "evasion"), hm_rec={str(th): set() for th in THETA_REC},
                 ww=ww, n_vol=0)
        self._register(r)
        tr = self.ranker == "tr"
        cheapest = min((b for b in BUNDLES if b[0] >= (self.tau_open() if tr else (R1_TAU if self.r1 else 1.0)) - 1e-9),
                       key=lambda b: b[1])
        r["target_reached"] = None
        if kind == "zero":
            pl = (0.0, BUNDLES[0], BUNDLES[0], 0, True)
        elif kind == "evasion":
            pl = (cheapest[1] * NF_EV, BUNDLES[0], cheapest, NF_EV, True)
        elif self.ranker == "rd":   # facts seed nothing under repeat-deal standing: no purchase raises the ring's seed
            pl = (0.0, BUNDLES[0], BUNDLES[0], 0, False)
        else:
            W = self.matrix()
            if tr:              # seed indicator: in the seed set or not; sub-agents are never seeds
                bundles = [(0.0, 0.0), (1.0, cheapest[1])]; sp_w = 0.0
            else:
                bundles = [b for b in BUNDLES if b[0] == 0 or b[0] >= R1_TAU - 1e-9] if self.r1 else list(BUNDLES)
                sp_w = MULT - 1
            r0 = ppr(W, self.seed_vec()[:, k], tol=1e-6, maxit=150)
            Qa = np.zeros(self.T); Qb = np.zeros(self.T)
            Qa[r["mem"][0]] = 1.0; Qa[r["spn"][0]] = sp_w
            Qb[r["mem"][1:]] = 1.0; Qb[r["spn"][1:]] = sp_w
            ua = ppr(W, Qa, tol=1e-6, maxit=150); ub = ppr(W, Qb, tol=1e-6, maxit=150)
            v = np.sort(r0[self.honest_elig(k)])[::-1]
            h = r["mem"][0]; base, u_h, u_s = float(r0[h]), float(ua[h]), float(ub[h]) / (m - 1)
            for tg in [t_ for t_ in (target, 5, 10, 20) if t_ >= target]:
                pl = self.plan(base, u_h, u_s, m, v[min(tg, len(v)) - 1] * (1 + 1e-9), bundles, "star")
                if pl[4]:
                    r["target_reached"] = tg; break
            else:
                pl = (0.0, bundles[0], bundles[0], 0, False)
            if tr:              # map the indicator back to the cheapest fact bundle that admits a seed
                pl = (pl[0], (cheapest[0] * pl[1][0], pl[1][1]), (cheapest[0] * pl[2][0], pl[2][1]), pl[3], pl[4])
        self._apply(r, pl)
        self.standing()
        v = np.sort(self.r[self.honest_elig(k), k])[::-1]
        r["rank_entry"] = int(1 + np.sum(v > self.r[r["mem"][0], k])); r["n_elig_entry"] = int(len(v))
        return r

    def person_shares(self, d, k):
        """Share of node d's standing in context k supplied by each person's facts (reverse walk, NSim.collateral)."""
        W = self.matrix()
        rs = np.asarray(W.sum(1)).ravel(); inv = np.where(rs > 0, 1 / np.maximum(rs, 1e-300), 0.0)
        e = np.zeros(self.T); e[d] = 1.0; y = e.copy()
        for _ in range(400):
            yn = e + ALPHA * inv * (W @ y)
            if np.abs(yn - y).max() < 1e-10:
                y = yn; break
            y = yn
        c = self.seed_vec()[:, k] * y
        return np.bincount(self.owner, weights=c, minlength=self.T) / max(c.sum(), 1e-300)

    def _voluntary(self):
        """Voluntary whitewashing: an identity that has taken ww frauds and is not yet detected is abandoned and a fresh
        identity (same bundle) takes its slot. Not a catch: no mark, no revocation event."""
        for r in self.rings:
            if not r.get("ww"):
                continue
            go = [j for j in range(r["m"]) if r["alive"][j] and r["rev_at"][j] < 0 and self.nfr[r["mem"][j]] >= r["ww"]]
            for j in sorted(go):
                self.active[r["mem"][j]] = False; self.active[r["spn"][j]] = False; r["alive"][j] = False
            for j in sorted(go):
                self._replace_slot(r, j); self._register(r, [j]); r["persons"] += 1; r["n_vol"] += 1

    def _revocations(self):
        t = self.t
        self._voluntary()
        for r in self.rings:
            due = np.nonzero((r["rev_at"] >= 0) & (t >= r["rev_at"]) & r["alive"])[0]
            if len(due) == 0:
                continue
            k = r["k"]; kill = set(int(j) for j in due); honest = set()
            if self.r2:
                for j in due:
                    sh = self.person_shares(int(r["mem"][j]), k)
                    ring_sh = sh[r["mem"]] * r["alive"]
                    hon_idx = np.nonzero((self.coal < 0) & (sh > 0))[0]
                    hsh = sh[hon_idx]; hae = self.ae[hon_idx]
                    for th in THETA_REC:
                        r["hm_rec"][str(th)].update(int(i) for i in hon_idx[hsh >= th])
                    kill |= set(int(i) for i in np.nonzero(ring_sh >= self.mark_theta)[0])
                    honest |= set(int(i) for i in hon_idx[hsh >= self.mark_theta])
                    r["events"].append(dict(t=int(t), slot=int(j), hub=int(j == 0),
                                            ring_share=float(ring_sh.sum()), honest_share=float(hsh.sum()),
                                            max_honest_share=float(hsh.max()) if len(hsh) else 0.0,
                                            honest_ge={str(th): int((hsh >= th).sum()) for th in THETA_REC},
                                            honest_ae_ge={str(th): int(((hsh >= th) & hae).sum()) for th in THETA_REC},
                                            ring_ge={str(th): int((ring_sh >= th).sum()) for th in THETA_REC}))
            for j in sorted(kill):
                self.active[r["mem"][j]] = False; self.active[r["spn"][j]] = False
                self.marked[r["mem"][j], k] = self.r2
                r["alive"][j] = False; r["rev_at"][j] = -1; r["n_rev"] += 1
            for i in honest:
                self.marked[i, k] = True
            r.setdefault("honest_marked", set()).update(honest)
            for j in sorted(kill):            # hub first: refilled spokes then link to the new hub
                self._replace_slot(r, j); self._register(r, [j]); r["persons"] += 1

    def _prior_mean(self, elig, k, r):
        mu = super()._prior_mean(elig, k, r)
        if self.prior_fresh is not None:      # Run D3: arrival prior mean other than 0.9
            mu[self.fresh(elig)] = self.prior_fresh
        return mu

    # ---------------- arrivals-included subsample (manyarm sub_ts_s200_new, arrivals added as they register) ----------------
    def draw_subsets(self):
        rs = np.random.default_rng(7000 + self.seed)
        self.sub_inc = {}
        for kk in range(K):
            e = np.nonzero(self.provider & self.active & self.claims[:, kk] & ~self.is_new)[0]
            n_inc = self.s_sub - (int(np.sum(self.is_new[self.new] & self.claims[self.new, kk])) if self.new is not None else 0)
            self.sub_inc[kk] = np.sort(e[rs.permutation(len(e))][:n_inc])

    def _select_capped(self, k, rq, req, elig, r, rng):
        if not (self.live and self.policy == "sub_ts"):
            return super()._select_capped(k, rq, req, elig, r, rng)
        insub = np.zeros(self.T, bool); insub[self.sub_inc[k]] = True; insub[elig[self.is_new[elig]]] = True
        sub = elig[insub[elig]]
        self.policy = "thompson"
        out = super()._select_capped(k, rq, req, sub, r, rng)
        pend = np.nonzero(out < 0)[0]
        if len(pend):               # overflow of the subset's capacity: the standing rule among the other providers
            self.policy = "standing"
            out[pend] = super()._select_capped(k, rq[pend], req, elig[~insub[elig]], r, rng)
        self.policy = "sub_ts"
        return out

    # ---------------- Run A: repeat deals, record, feedback window ----------------
    def _indep(self, req, prov):
        """Requester independent of the provider: not its owner, no seed-graph edge (funding, delegation, invite,
        attack edge) between the requester and the provider or the provider's owner. Edge lists are append-only."""
        if self._nbr_n < len(self.s_src):
            src = np.concatenate([np.asarray(x, np.int64) for x in self.s_src[self._nbr_n:]])
            dst = np.concatenate([np.asarray(x, np.int64) for x in self.s_dst[self._nbr_n:]])
            self._nbr_keys = np.union1d(self._nbr_keys, np.r_[src * self.T + dst, dst * self.T + src])
            self._nbr_n = len(self.s_src)
        kk = self._nbr_keys; T = self.T; own = self.owner[prov]

        def adj(a, b):
            key = a.astype(np.int64) * T + b
            if len(kk) == 0:
                return np.zeros(len(key), bool)
            pos = np.searchsorted(kk, key).clip(0, len(kk) - 1)
            return kk[pos] == key
        return (own != req) & (prov != req) & ~adj(req, prov) & ~adj(req, own)

    def _record(self, req, prov, intent, ret):
        ind = self._indep(req, prov)
        np.add.at(self.h_rec, (prov[ind], intent[ind]), ret[ind].astype(float))
        np.add.at(self.n_ret, prov, ret.astype(float))

    def _feedback(self, t):
        """Apply every queued outcome whose window has closed (due round <= t), in round order."""
        keep = []
        for it in self.fb_queue:
            if it[0] <= t:
                _, rq_, pv_, in_, rt_ = it
                self._add_interactions(rq_, pv_, rt_)
                np.add.at(self.S_obs, (pv_, in_), rt_.astype(float))
                np.add.at(self.F_obs, (pv_, in_), (~rt_).astype(float))
                self._record(rq_, pv_, in_, rt_)
            else:
                keep.append(it)
        self.fb_queue = keep

    H_BUCKETS = (0, 1, 5, 20, 100, 500)      # record buckets for W(h): 0, 1-4, 5-19, 20-99, 100-499, 500+

    def _wh_start(self):
        k = self.k_new; el = self.honest_elig(k)
        b = np.searchsorted(np.asarray(self.H_BUCKETS), self.h_rec[el, k], side="right") - 1
        self._wh = (el, b, np.zeros(self.T))

    # ---------------- one round ----------------
    def step(self):
        t = self.t
        self._revocations()
        W = self.matrix(); r = self.standing(W)
        ex = np.random.default_rng([self.seed, 77, t])
        R = self.Wd["R"]
        people = np.nonzero(self.is_person & self.active & (self.coal < 0))[0]
        req = ex.choice(people, size=R)
        u = ex.random(R)[:, None]; usucc = ex.random(R); udet = ex.random(R)
        intent = (self.theta[req].cumsum(1) < u).sum(1).clip(0, K - 1)
        self._last = (req, intent, usucc, udet)
        prov = -np.ones(R, int)
        lg = self.lg if self.live else None
        if lg is not None and "wh_n" in lg and (t - self._t_live) % 20 == 0:
            self._wh_start()
        if lg is not None and self.k_new is not None:
            el = self.elig(self.k_new); fr = self.fresh(el)
            self._fresh_inc = el[fr & ~self.is_new[el]]
            lg["fresh_inc_k"].append(int(len(self._fresh_inc))); lg["fresh_ring_k"].append(int((fr & (self.coal[el] >= 0)).sum()))
            vals = np.sort(r[el, self.k_new])
            rk = len(vals) - np.searchsorted(vals, r[self.new, self.k_new], side="right") + 1
            lg["best_new_rank"].append(int(rk.min()))
        for k in range(K):
            rq = np.nonzero(intent == k)[0]
            if len(rq) == 0:
                continue
            el = self.elig(k)
            if len(el) == 0:
                continue
            prov[rq] = self._select_capped(k, rq, req, el, r, self.prng)
        idx = np.nonzero((prov >= 0) & (prov != req))[0]
        req, prov, intent = req[idx], prov[idx], intent[idx]
        p = self.p_of(req, prov, intent)
        fraud = self.coal[prov] >= 0
        succ = (usucc[idx] < p) & ~fraud
        if self.rdelay <= 0:       # stored code path (r = 0): outcome observed at once
            self._add_interactions(req, prov, succ)
            np.add.at(self.hist, prov, 1)
            np.add.at(self.S_obs, (prov, intent), succ.astype(float))
            np.add.at(self.F_obs, (prov, intent), (~succ).astype(float))
            self._record(req, prov, intent, succ)
        else:                       # repeat-deal feedback: return / no return seen after the window of r rounds
            np.add.at(self.hist, prov, 1)
            self.fb_queue.append((t + int(self.rdelay), req, prov, intent, succ))
            self._feedback(t)
        self.N_k += np.bincount(intent, minlength=K)
        # detection: a fraud at request position i is detected iff udet[i] < p_det (coupled across conditions)
        if fraud.any() and self.p_det > 0:
            for node in np.unique(prov[fraud & (udet[idx] < self.p_det)]):
                rid, j = self.slot_of[int(node)]
                rr = self.rings[rid]
                if rr["alive"][j] and rr["mem"][j] == node and rr["rev_at"][j] < 0:
                    rr["rev_at"][j] = t + self.tau + 1
        if fraud.any():
            np.add.at(self.nfr, prov[fraud], 1.0)
        for rr in self.rings:
            rr["frauds"] += int(np.isin(prov[fraud], rr["mem"]).sum()) if fraud.any() else 0
        if lg is not None:
            self._track(lg, req, prov, intent, p, succ, fraud)
        self.t += 1

    def _track(self, lg, req, prov, intent, p, succ, fraud):
        k = self.k_new; mk = intent == k
        lg["n_all"].append(int(len(prov))); lg["p_all"].append(float(p.sum()))
        lg["n_k"].append(int(mk.sum())); lg["p_k"].append(float(p[mk].sum())); lg["succ_k"].append(int(succ[mk].sum()))
        lg["ring_k"].append(int((fraud & mk).sum())); lg["fraud_all"].append(int(fraud.sum()))
        isn = np.isin(prov, self.new)
        lg["new_k"].append(int(isn.sum()))
        lg["sel_fresh_inc_k"].append(int((mk & np.isin(prov, self._fresh_inc)).sum()))
        pos = {int(n): i for i, n in enumerate(self.new)}
        bn = (self.t - self._t_live) // 20        # live-round bin (go_live at round T0 in every forest run)
        if "wh_n" in lg and self._wh is not None:
            el, b, dk = self._wh
            np.add.at(dk, prov[mk], 1.0)
            if (self.t - self._t_live) % 20 == 19 and 0 <= bn < lg["wh_n"].shape[0]:
                nbk = lg["wh_n"].shape[1]
                lg["wh_n"][bn] += np.bincount(b, minlength=nbk)
                lg["wh_deals"][bn] += np.bincount(b, weights=dk[el], minlength=nbk)
                hk = self.h_rec[:, k]
                lg["wh_dh"][bn] += np.bincount(b, weights=hk[el], minlength=nbk)
        for n_, s_ in zip(prov[isn], succ[isn]):
            i = pos[int(n_)]
            if "new_deals_bin" in lg and 0 <= bn < lg["new_deals_bin"].shape[1]:
                lg["new_deals_bin"][i, bn] += 1; lg["new_ret_bin"][i, bn] += int(s_)
            lg["new_sel"][i] += 1
            if lg["new_first_sel"][i] is None:
                lg["new_first_sel"][i] = self.t - T0 + 1
            if s_ and lg["new_first_succ"][i] is None:
                lg["new_first_succ"][i] = self.t - T0 + 1
        # capacity-capped oracle over all active honest providers claiming k (marked ones included)
        ref = np.nonzero(self.provider & self.active & self.claims[:, k] & (self.coal < 0))[0]
        if mk.any() and len(ref):
            _, val = self._oracle_assign(req[mk], ref, k, np.full(len(ref), self.cap))
            lg["vstar_k"].append(float(val.sum()))
        else:
            lg["vstar_k"].append(0.0)

    def go_live(self, H):
        self.live = True
        self.lg = dict(n_all=[], p_all=[], n_k=[], p_k=[], succ_k=[], ring_k=[], fraud_all=[], new_k=[], vstar_k=[],
                       best_new_rank=[], fresh_inc_k=[], fresh_ring_k=[], sel_fresh_inc_k=[], new_sel=[0] * len(self.new), new_first_sel=[None] * len(self.new),
                       new_first_succ=[None] * len(self.new))
        nb = int(H) // 20; nbk = len(self.H_BUCKETS); self._t_live = self.t
        self.lg.update(new_deals_bin=np.zeros((len(self.new), nb), int), new_ret_bin=np.zeros((len(self.new), nb), int),
                       wh_n=np.zeros((nb, nbk)), wh_deals=np.zeros((nb, nbk)), wh_dh=np.zeros((nb, nbk)))


# borrowed, unedited ring methods of the published A2 simulator
for _nm in ("_alloc", "_init_member", "_edges", "add_ring", "set_mass", "_replace_slot", "_apply"):
    setattr(JointSim, _nm, getattr(MSim, _nm))
JointSim.plan = staticmethod(MSim.plan)


def setup_common(Wd, seed, n_att=6000):
    """Common state at entry for one seed: world, 10 warm-up rounds (standing, R1 off, no ring), newcomers."""
    Wd = dict(Wd); Wd["Q"] = S_SCALE * np.asarray(Wd["Q"], float)
    s = JointSim(Wd, seed, n_att=n_att)
    k = int(np.random.default_rng(800 + seed).integers(K)); s.k_new = k
    for _ in range(T0):
        s.step()
    el = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    bv = s.Q[el] * s.skill[el, k]
    b_max = float(bv.max()); q_new = min(Q_CAP, b_max + 0.05); s.q_new = q_new
    new = s.add_newcomers(10, k, Q=q_new, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True; s.new = new
    s.diag = dict(k=k, b_max=b_max, q_new=q_new, n_elig_incumbents=int(len(el)))
    return s


def run_condition(base, r1, r2, r3, tau, H, ring=True, att="ring", target=TARGET, ranker="standing", theta=THETA, rdelay=0,
                  prior=None, s_sub=None):
    s = copy.deepcopy(base)
    s.r1, s.r2, s.tau, s.ranker, s.mark_theta = bool(r1), bool(r2), int(tau), ranker, float(theta)
    s.rdelay = int(rdelay)
    if prior is not None:
        s.prior_fresh = float(prior)
    if s_sub is not None:
        s.s_sub = int(s_sub)
    s.policy = R3_POL[int(r3)]
    k = s.k_new
    s.draw_subsets()
    s.r = None; s.standing()
    hel = s.honest_elig(k)
    unseeded = float((s.seed_vec()[hel, k] <= 0).mean())
    rg = s.enter_ring(k, att, target) if ring else None       # enter_ring ends with a standing update
    if not ring:
        s.standing()
    s.go_live(H)
    for _ in range(H):
        s.step()
    lg = s.lg
    out = dict(r1=int(r1), r2=int(r2), r3=int(r3), tau=int(tau), ring=int(ring), att=att if ring else "none",
               target=int(target), ranker=ranker, theta=float(theta), H=H, **s.diag,
               unseeded_honest_share_k=unseeded, rdelay=int(rdelay),
               **{kk: (lg[kk].tolist() if isinstance(lg[kk], np.ndarray) else lg[kk]) for kk in lg})
    if prior is not None:
        out["prior"] = float(prior)
    if s_sub is not None:
        out["s_sub"] = int(s_sub)
    out["h_buckets"] = list(s.H_BUCKETS)
    out["new_h_end"] = s.h_rec[s.new, k].tolist()
    if rg is not None:
        spend = np.zeros(H)
        for tt, c in rg["spend"]:
            if tt - T0 < H:
                spend[max(tt - T0, 0)] += c
        hm = rg.get("honest_marked", set())
        aeset = set(int(i) for i in np.nonzero(s.ae)[0])
        out["ring_info"] = dict(first_cost=float(np.sum(rg["slot_cost"])), slot_mass=np.asarray(rg["slot_mass"]).tolist(),
                                target_reached=rg["target_reached"], rank_entry=rg["rank_entry"],
                                feasible=bool(rg["feasible"]), n_rev=int(rg["n_rev"]), persons=int(rg["persons"]),
                                m=int(rg["m"]), frauds=int(rg["frauds"]), spend=spend.tolist(), n_events=len(rg["events"]),
                                events=rg["events"], honest_marked=len(hm), honest_marked_ae=len(hm & aeset),
                                n_ae=len(aeset),
                                rec_marked={th: len(v_) for th, v_ in rg["hm_rec"].items()},
                                rec_marked_ae={th: len(v_ & aeset) for th, v_ in rg["hm_rec"].items()},
                                n_vol=int(rg.get("n_vol", 0)), ww=rg.get("ww"),
                                newcomers_marked=int(np.isin(np.asarray(sorted(hm), int), s.new).sum()),
                                honest_marked_providers_k=int(sum(1 for i in hm if s.provider[i] and s.claims[i, k])))
    return out
