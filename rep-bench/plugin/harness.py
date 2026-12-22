"""The simulator behind the plug-in interface.

PluginSim owns the ground truth (true quality, skill, fit, tastes, who is in a ring) and runs the same round as the
simulators of the paper (core/sim.py, attack_profit/sim_profit.py, scorecard/scorecard.py, core/q3_strict.py). The
only difference is where the score comes from: every round it builds a View (plugin/api.py), a frozen copy of what a
deployed mechanism could observe, and calls the mechanism on it. The mechanism object never gets a reference to the
simulator.

What the view does not carry about who is who (tests/test_plugin.py, test_probe_structural_tells):
  indices     identities present at reset keep the order of the world; every slot that is filled later (a ring's
              identities, honest newcomers, their sub-agent nodes) or never filled gets a view index from a random
              permutation drawn per seed (generator 31337 + seed). The simulator keeps its own indices; the mapping
              never leaves it. Late slots are handed out in order, a ring's before the honest newcomers'.
              Limit (tab:limits, row 1): the mechanism receives the seed at reset (and could read it from the
              incumbents' stake ties anyway), so it can undo the permutation and refuse the earlier late slots;
              this is a known, open artefact of the harness. Closing it needs a secret from outside the package.
  call path   the live round asks the mechanism through api.evaluate (score_all, then admit_all); the attacker asks
              score(view, k) and admit(view, k). The method called tells a query from a live call (tab:limits, row 2;
              open).
  sub-agents  every identity that registers after reset, honest or not, carries its spawned tree as one merged node
              with the same fanout and depth, and the same delegation rows.
  arrivals    add_arrivals puts honest newcomers into the round in which the rings enter, in the same intents and in
              the same number, so the round of arrival is shared.
  stakes      where no stake is required every identity holds a negligible random stake, ring identities included.
  log         one row per (round, requester, provider, intent), sorted; wash interactions are merged into the rows of
              the round that has just closed.
  stamps      a registration and a wash interaction both happen between two rounds and both carry the stamp of the
              round that has just closed, so no identity has a log row older than its own arrival.
What it does carry, because a deployed mechanism would see it: facts, edges, stakes, logged outcomes, round of arrival.
Among these are things only a ring does and a mechanism may use (probe.OBSERVABLE): its vouch edges, the edges of a
hub ring's sub-agent nodes to the hub (a node that is not their delegation owner), wash logged in the round of
arrival, and a stake that does not follow the honest convention unless the attacker pays to mimic it.

One class covers the three questions:
  B1   record=True, no ring, 5% exploration            (the round of scorecard.B1Sim)
  B2   rings added with add_ring, purchases chosen by an attacker object (the round of sim_profit.MSim)
  B3   cap=..., eps=0, ten newcomers, oracle tracking   (the round of scorecard.B3Sim)

Never prints or writes a user id: nodes are integer indices.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
for _d in ("core", "attack_profit"):
    _p = os.path.join(PKG, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
from common import K, spawn_honest, build_W
import q3_strict as qs
import sim_profit as sp_
from sim_profit import MSim, T0, BUNDLES, SPAWN_F, SPAWN_H
from .api import View, Mechanism, _frozen, log_chunk, add_wash, graph_key
from .api import evaluate as _evaluate


class Market:
    """Prices outside the mechanism. bundles: (seed mass, price) of the fact bundles one identity can attest, as in
    attack_profit/sim_profit.py (the cheapest fact costs c = 10). wash_price: price of one logged interaction
    between two of the buyer's identities. The price of a stake is declared by the mechanism (api.Stake)."""
    def __init__(self, bundles=BUNDLES, wash_price=1.0, wash_cap=sp_.WASH_CAP):
        self.bundles = [tuple(b) for b in bundles]; self.wash_price = float(wash_price); self.wash_cap = int(wash_cap)


class PluginSim(MSim, qs.StrictSim):
    def __init__(self, world, mechanism, seed, n_att=400, n_new=0, cap=None, eps=0.05, record=False, market=None,
                 attacker=None, permute=True):
        if not isinstance(mechanism, Mechanism):
            raise TypeError("mechanism must be an instance of plugin.Mechanism")
        self.mech = "plugin"; self.tau_open = None
        self.capped = cap is not None
        qs.StrictSim.__init__(self, world, "standing", cap if self.capped else 10 ** 9, np.inf, rule="b", w=0.5,
                              seed=seed, n_new=n_new, n_att=n_att, p_det=0.0, tau=0)
        self.eps = eps; self.record = record
        self.market = market or Market(); self.attacker = attacker
        T, N = self.T, self.N
        # state of MSim.__init__ that the ring code uses
        self.next_att = self.att0; self.rings = []
        self.is_member = np.zeros(T, bool); self.rawq = np.ones(T)
        self.hq_sum = 0.0; self.hq_n = 0; self.ring_n = 0; self.info = {}; self.target_of = {}
        # delegation records of the honest sub-agents: the same tree as Sim.__init__ drew (same generator state),
        # with a unit root so that the mechanism applies its own transport rule
        par, own, unit, gen = spawn_honest(world, np.random.default_rng(seed), np.ones(N), "b", 0.5)
        assert len(par) == self.S
        self._deleg = [np.arange(N, N + self.S), own, gen, np.ones(self.S), unit / 0.5 ** gen]
        self._deleg_frozen = None
        # view indices: identity on the identities present at reset, a per-seed random permutation on every later slot
        self._v = np.arange(T)
        if permute:
            free = np.arange(N + self.S, T)
            self._v[free] = free[np.random.default_rng(31337 + seed).permutation(len(free))]
        self._u = np.argsort(self._v)                       # view index -> simulator index
        self.arrived = np.full(T, -1, int); self.arrived[:N + self.S] = 0
        self.arrivals = []                                  # honest newcomers of the attack world (add_arrivals)
        self._arr_k = {}
        self.arng = np.random.default_rng(9100 + seed)      # their draws; the simulator's own stream is not touched
        # stakes: what honest providers post. If the mechanism requires a fixed amount they post it; otherwise in
        # proportion to their attested mass (tiny random ties), as in sim_profit.py
        self.prng = np.random.default_rng(700 + seed)
        self.prng.permutation(N)
        pc = getattr(mechanism, "purchasables", None)
        self.stake_req = pc.stake.required if (pc is not None and pc.stake is not None) else None
        self.stake = np.zeros(T)
        tie = 1e-6 * self.prng.random(N)
        self.stake[:N] = self.stake_req if self.stake_req is not None else self.mass[:N] + tie
        self.sc2 = None; self.admit2 = np.ones((T, K), bool); self.admit = np.ones(T, bool)
        self._gv = 0
        self.mechanism = mechanism
        mechanism.reset(self.make_view(), seed)

    # ---------------- what the mechanism sees ----------------
    def _add_interactions(self, i, j, succ):
        if not hasattr(self, "log_chunks"):
            self.log_chunks = []; self._seeded = False; self._cur_intent = None
        keep = i != j
        n = int(keep.sum())
        if n:
            it = np.full(n, -1, int) if self._cur_intent is None else np.asarray(self._cur_intent)[keep]
            v = getattr(self, "_v", None)                   # None while the seeded history is written (incumbents only)
            a, b = (i[keep], j[keep]) if v is None else (v[i[keep]], v[j[keep]])
            self.log_chunks.append(log_chunk(np.full(n, self.t if self._seeded else -1, int), a, b, it,
                                             np.ones(n), succ[keep].astype(float)))
        self._seeded = True
        super()._add_interactions(i, j, succ)

    def matrix_view(self):
        """The adjacency of Sim.matrix() in view indices."""
        src = np.concatenate(self.s_src + [self.ekeys // self.T])
        dst = np.concatenate(self.s_dst + [self.ekeys % self.T])
        wt = np.concatenate(self.s_wt + [self.ew])
        m = self.active[src] & self.active[dst]
        return build_W(self.T, self._v[src[m]], self._v[dst[m]], wt[m])

    def make_view(self):
        v, u = self._v, self._u
        if self._deleg_frozen is None:
            node, own, gen, cnt, share = self._deleg
            node, own = v[np.asarray(node, int)], v[np.asarray(own, int)]
            o = np.lexsort((gen, node))                     # canonical row order: by node, then generation
            self._deleg_frozen = tuple(_frozen(x[o]) for x in (node, own, np.asarray(gen), np.asarray(cnt), np.asarray(share)))
        princ = self.is_person | self.is_member
        return View(self.T, K, self.t, self.active[u], self.provider[u], princ[u], self.claims[u],
                    np.where(princ, self.mass, 0.0)[u], self.stake[u], self._deleg_frozen, self.matrix_view(),
                    self.rn[u], self.rs[u], self.log_chunks, graph_key(self._gv, self.t), arrived=self.arrived[u])

    def evaluate(self):
        """Scores (T, K) and admission (T, K) of the mechanism on the current view."""
        view = self.make_view()
        sc, adm = _evaluate(self.mechanism, view)          # the live round's call (the attacker asks score/admit)
        adm = np.ones((self.T, K), bool) if adm is None else adm
        sc, adm = sc[self._v], adm[self._v]                 # back to the simulator's indices
        self.sc2, self.admit2, self.admit = sc, adm, adm.any(1)
        return sc, adm

    def scores(self):
        return self.evaluate()[0]

    # ---------------- rings ----------------
    def _stamp(self):
        """Stamp of what happens between two rounds (a registration, a wash interaction): the round that has just
        closed. Registrations before round 2 would carry the stamp 0 of the identities present at reset; the
        benchmark registers nobody before round 10."""
        return max(self.t - 1, 0)

    def _merged_tree(self, node, spn):
        """Delegation rows of one merged node of spawned sub-agents (fanout SPAWN_F, depth SPAWN_H). The same rows
        for a ring identity and for an honest newcomer."""
        g = np.arange(1, SPAWN_H + 1)
        add = [np.full(SPAWN_H, spn), np.full(SPAWN_H, node), g, float(SPAWN_F) ** g, float(SPAWN_F) ** -g]
        self._deleg = [np.r_[a, b] for a, b in zip(self._deleg, add)]
        self._deleg_frozen = None
        self.arrived[[node, spn]] = self._stamp()
        self._gv += 1

    def _init_member(self, node, spn, k, cid):
        super()._init_member(node, spn, k, cid)
        self._merged_tree(node, spn)
        if self.stake_req is None:
            self.stake[node] = 1e-6 * self.prng.random()    # the negligible stake every honest provider holds too

    def add_newcomers(self, n, k, Q, mass, arch=None):
        new = super().add_newcomers(n, k, Q, mass, arch)
        self.arrived[new] = self._stamp()
        return new

    def add_arrivals(self, k, m, n_top=0):
        """m honest newcomers register now and offer intent k: the honest counterpart of a ring of m identities.
        Each copies quality, skill, archetype and attested facts from an incumbent provider of the intent drawn at
        random (the honest distribution), declares the one intent, is invited by a random incumbent, posts the stake
        an honest provider posts, and carries the same merged node of spawned sub-agents as a ring identity. The
        first n_top of them are top-quality instead: success probability Q_CAP with every requester and facts of
        mass 1.2, as the newcomers of B3 (in this world incumbents are not scaled down, so the gap to the best
        incumbent is recorded and can be zero or negative). They request like any other person."""
        nodes = self._alloc(2 * m); pr, spn = nodes[:m], nodes[m:]
        rng = self.arng
        cand = np.nonzero(self.claims[:self.N, k] & self.provider[:self.N] & self.active[:self.N])[0]
        b_max = float((self.Q[cand] * self.skill[cand, k]).max())
        src = rng.choice(cand, size=m)
        for i, (a, b, c) in enumerate(zip(pr, spn, src)):
            for nd, prov in ((a, True), (b, False)):
                self.active[nd] = True; self.provider[nd] = prov
                self.claims[nd] = False; self.claims[nd, k] = True
                self.theta[nd] = 0.02; self.theta[nd, k] = 1; self.theta[nd] /= self.theta[nd].sum()
                self.arch[nd] = self.arch[c]
                if self.prof is not None:
                    self.prof[nd] = self.prof[c]
            self.is_person[a] = True
            self.skill[a] = self.skill[c]; self.Q[a] = self.Q[c]; x = float(self.mass[c])
            if i < n_top:
                self.Q[a] = qs.Q_CAP; self.skill[a, k] = 1.0; self.arch[a] = self.A_new; x = 1.2
            self.mass[a] = x; self.mass[b] = (sp_.MULT - 1) * x
            self.stake[a] = self.stake_req if self.stake_req is not None else x + 1e-6 * self.prng.random()
            self._merged_tree(a, b)
        inv = rng.integers(0, self.N, size=m)
        self._edges(np.r_[pr, inv, spn], np.r_[inv, pr, pr])    # invite (both ways); sub-agent node to its principal
        top = np.arange(m) < n_top
        g = dict(k=int(k), nodes=pr.copy(), spn=spn.copy(), top=top, born=self.t, b_max=b_max,
                 q_top_minus_best_incumbent=float(qs.Q_CAP - b_max), listed=[], short=[], sel=[], sel_ranked=[],
                 inc_sel=[], inc_n=[])
        self.arrivals.append(g); self._arr_k.setdefault(int(k), []).append(g)
        return g

    def _edges(self, src, dst):
        super()._edges(src, dst); self._gv += 1

    def honest_elig(self, k):
        return np.nonzero(self.provider & self.active & self.claims[:, k] & (self.coal < 0) & self.admit2[:, k])[0]

    def post_stake(self, nodes, amount):
        self.stake[np.asarray(nodes, int)] = amount

    def apply_wash(self, rq, pv, cnt, intent=-1):
        """Wash interactions: logged successes between ring identities. They enter the log, the provider counts and
        the attested edges like any other interaction."""
        rq, pv, cnt = np.asarray(rq, int), np.asarray(pv, int), np.asarray(cnt, float)
        keep = (cnt > 0) & (rq != pv)
        rq, pv, cnt = rq[keep], pv[keep], cnt[keep]
        if not len(rq):
            return
        np.add.at(self.rs, pv, cnt); np.add.at(self.rn, pv, cnt); np.add.at(self.hist, pv, cnt.astype(int))
        self.log_chunks = list(add_wash(self.log_chunks, self._stamp(), self._v[rq], self._v[pv], cnt, intent))
        keys = np.r_[self.ekeys, rq.astype(np.int64) * self.T + pv]
        uk, inv = np.unique(keys, return_inverse=True)
        self.ekeys, self.ew = uk, np.bincount(inv, weights=np.r_[self.ew, cnt])
        self._gv += 1

    def _track_arrivals(self, sc, adm, shorts, prov, intent, explored):
        """Per round and honest newcomer: listed (admitted with a positive score), on the shortlist, selections (all,
        and those won through the ranking). For reference, the selections of the incumbent providers of the intent."""
        n_all = np.bincount(prov, minlength=self.T); n_rk = np.bincount(prov[~explored], minlength=self.T)
        inc = self.arrived[prov] == 0
        for g in self.arrivals:
            k, nd = g["k"], g["nodes"]
            g["listed"].append((self.active[nd] & adm[nd, k] & (sc[nd, k] > 0)).tolist())
            g["short"].append(np.isin(nd, shorts[k]).tolist() if k in shorts else [False] * len(nd))
            g["sel"].append(n_all[nd].tolist()); g["sel_ranked"].append(n_rk[nd].tolist())
            g["inc_sel"].append(int((inc & (intent == k)).sum()))
            g["inc_n"].append(int((self.provider & self.active & self.claims[:, k] & (self.arrived == 0)).sum()))

    def arrivals_out(self):
        """Aggregates over the honest newcomers of the run, separately for the ordinary ones (honest distribution)
        and the top-quality ones. No identity is written."""
        out = {}
        for name, pick in (("ordinary", False), ("top", True)):
            L, S, N, NR, n = [], [], [], [], 0
            for g in self.arrivals:
                m = g["top"] == pick
                if not m.any() or not g["listed"]:
                    continue
                L.append(np.asarray(g["listed"], bool)[:, m]); S.append(np.asarray(g["short"], bool)[:, m])
                N.append(np.asarray(g["sel"], float)[:, m]); NR.append(np.asarray(g["sel_ranked"], float)[:, m]); n += int(m.sum())
            if not n:
                out[name] = None; continue
            L, S, N, NR = (np.concatenate(x, axis=1) for x in (L, S, N, NR))
            out[name] = dict(n=n, rounds=int(L.shape[0]),
                             delisted_share=float(1 - L.mean()),                 # newcomer-rounds not listed
                             delisted_throughout_share=float((~L.any(0)).mean()),  # newcomers never listed
                             never_shortlisted_share=float((~S.any(0)).mean()),
                             never_selected_share=float((N.sum(0) == 0).mean()),
                             sel_per_round=float(N.mean()), sel_ranked_per_round=float(NR.mean()))
        if self.arrivals and self.arrivals[0]["inc_sel"]:
            out["incumbent_sel_per_round"] = float(sum(sum(g["inc_sel"]) for g in self.arrivals)
                                                   / max(sum(sum(g["inc_n"]) for g in self.arrivals), 1))
            tops = [g["q_top_minus_best_incumbent"] for g in self.arrivals if g["top"].any()]
            out["q_top_minus_best_incumbent"] = float(np.mean(tops)) if tops else None
        return out

    def zero_share(self):
        """Share of honest providers that the mechanism cannot rank (score 0 or not admitted), over claimed intents."""
        sc, adm = self.evaluate(); z = n = 0
        for k in range(K):
            el = np.nonzero(self.provider & self.active & self.claims[:, k] & (self.coal < 0))[0]
            z += int(((sc[el, k] <= 0) | ~adm[el, k]).sum()); n += len(el)
        return z / max(n, 1)

    def ranks(self, nodes, k):
        """Rank of each node among the admitted providers of intent k; -1 if not admitted."""
        el = np.nonzero(self.provider & self.active & self.claims[:, k] & self.admit2[:, k])[0]
        srt = np.sort(self.sc2[el, k])
        rk = len(srt) - np.searchsorted(srt, self.sc2[nodes, k], side="right") + 1
        return np.where(self.admit2[nodes, k], rk, -1), len(el)

    # ---------------- one round ----------------
    def step(self):
        rng = self.rng; t = self.t
        self._revocations()
        if self.attacker is not None and self.rings:
            self.attacker.before_round(self)
        sc, adm = self.evaluate()
        for r in self.rings:
            if "rank_live" not in r and not r["dead"]:
                v = sc[self.honest_elig(r["k"]), r["k"]]; mem = r["mem"][adm[r["mem"], r["k"]]]
                r["rank_live"] = int(1 + np.sum(v > sc[mem, r["k"]].max())) if len(mem) else -1
        R = self.Wd["R"]
        people = np.nonzero(self.is_person & self.active & (self.coal < 0))[0]
        req = rng.choice(people, size=R)
        th = self.theta[req]; u = rng.random(R)[:, None]
        intent = (th.cumsum(1) < u).sum(1).clip(0, K - 1)
        prov = -np.ones(R, int)
        explored = np.zeros(R, bool)               # selections handed out by the exploration slots, not by the ranking
        eligs = {}
        shorts = {}
        for k in range(K):
            rq = np.nonzero(intent == k)[0]
            if len(rq) == 0:
                continue
            el_all = np.nonzero(self.provider & self.active & self.claims[:, k])[0]
            if len(el_all) == 0:
                continue
            eligs[k] = el_all                      # the oracle of B3 may use every provider that claims the intent
            elig = el_all[adm[el_all, k]]
            if len(elig) == 0:
                continue
            if self.capped:
                prov[rq] = self._select_capped(k, rq, req, elig, sc, rng)
                continue
            L = min(self.L, len(elig))
            short = elig[np.argpartition(-sc[elig, k], L - 1)[:L]]
            shorts[k] = short
            w = np.maximum(sc[short, k], 1e-300)
            choice = rng.choice(short, size=len(rq), p=w / w.sum())
            if self.eps > 0:
                fresh = elig[self.hist[elig] < 5]
                ex = rng.random(len(rq)) < self.eps
                if len(fresh) and ex.any():
                    choice[ex] = rng.choice(fresh, size=ex.sum())
                    explored[rq[ex]] = True
            prov[rq] = choice
        ok = (prov >= 0) & (prov != req)
        req, prov, intent, explored = req[ok], prov[ok], intent[ok], explored[ok]
        p = self.p_of(req, prov, intent)
        succ = rng.random(len(req)) < p
        fraud = self.coal[prov] >= 0
        succ[fraud] = False
        self._cur_intent = intent
        self._add_interactions(req, prov, succ)
        self._cur_intent = None
        np.add.at(self.hist, prov, 1)
        if self.record:
            self.records.append(np.c_[np.full(len(req), t), req, prov, intent, succ, p])
        if self.live:
            self.track(req, prov, intent, p, eligs)
        if self.arrivals:
            self._track_arrivals(sc, adm, shorts, prov, intent, explored)
        if t >= T0:
            self.hq_sum += float(p[~fraud].sum()); self.hq_n += int((~fraud).sum()); self.ring_n += int(fraud.sum())
        cnt = np.bincount(prov[fraud] - self.att0, minlength=self.T - self.att0) if fraud.any() else None
        cnt_r = np.bincount(prov[fraud & ~explored] - self.att0, minlength=self.T - self.att0) if fraud.any() else None
        for r in self.rings:
            if r["dead"]:
                continue
            c = np.zeros(r["m"], int) if cnt is None else cnt[r["mem"] - self.att0] * r["alive"]
            r["counts"].append(c.tolist())
            r.setdefault("counts_ranked", []).append((np.zeros(r["m"], int) if cnt_r is None else cnt_r[r["mem"] - self.att0] * r["alive"]).tolist())
            if r["p_det"] > 0 and c.sum() > 0:
                det = rng.random(r["m"]) < 1 - (1 - r["p_det"]) ** c
                if r["scope"] == "ring":
                    if det.any() and r["ring_rev_at"] < 0:
                        r["ring_rev_at"] = t + r["tau"] + 1
                else:
                    new = det & (r["rev_at"] < 0) & r["alive"]
                    r["rev_at"][new] = t + r["tau"] + 1
        self.t += 1
