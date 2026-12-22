"""Agent-based simulation core. Generic over a seed world (real-data forest or SYNTHETIC playground)."""
import numpy as np
import scipy.sparse as sp
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


class Sim:
    def __init__(self, world, rule="b", w=0.5, seed=0, eps=0.05, L=20, kappa=0.0,
                 n_new=0, n_att=0, p_det=0.1, tau=3, honest_spawn=True, fresh_gate=0.0):
        self.Wd = world; self.rule = rule; self.w = w; self.rng = rng = np.random.default_rng(seed)
        self.eps, self.L, self.kappa, self.p_det, self.tau = eps, L, kappa, p_det, tau
        self.fresh_gate = fresh_gate   # exploration pool: fresh providers (<5 interactions) with mass >= gate
        N = world["N"]; self.N = N
        if honest_spawn:
            sp_par, sp_own, sp_mass, _ = spawn_honest(world, rng, world["mass"], rule, w)
        else:
            sp_par = sp_own = np.zeros(0, int); sp_mass = np.zeros(0)
        S = len(sp_par); self.S = S
        self.new0 = N + S; self.att0 = N + S + n_new
        T = N + S + n_new + n_att; self.T = T
        self.mass = np.zeros(T); self.mass[:N] = world["mass"]; self.mass[N:N + S] = sp_mass
        self.theta = np.zeros((T, K)); self.theta[:N] = world["theta"]
        self.theta[N:N + S] = world["theta"][sp_own]
        self.claims = np.zeros((T, K), bool); self.claims[:N] = world["claims"]
        self.claims[N:N + S] = world["claims"][sp_own]     # sub-agents carry their principal's claims
        self.skill = np.zeros((T, K)); self.skill[:N] = world["skill"]
        self.Q = np.zeros(T); self.Q[:N] = world["Q"]
        self.arch = np.zeros(T, int); self.arch[:N] = world["arch"]
        self.fit = world["fit"]
        self.prof = None
        if world.get("profile") is not None:
            self.prof = np.zeros((T, world["profile"].shape[1])); self.prof[:N] = world["profile"]
        self.active = np.zeros(T, bool); self.active[:N + S] = True
        self.provider = np.zeros(T, bool); self.provider[:N] = True
        self.is_person = np.zeros(T, bool); self.is_person[:N] = True
        self.coal = -np.ones(T, int)            # coalition id for attacker nodes
        self.hist = np.zeros(T, int)
        # static edges: seed-world edges + delegation (symmetric)
        self.s_src = [world["src"], sp_par, np.arange(N, N + S)]
        self.s_dst = [world["dst"], np.arange(N, N + S), sp_par]
        self.s_wt = [world["wt"], np.ones(S), np.ones(S)]
        # interaction edges (requester -> provider), dict-free sorted key arrays
        self.ekeys = np.zeros(0, np.int64); self.ew = np.zeros(0)
        self.coalitions = []        # dicts: nodes, revoke_at, revoked, k
        self.records = []
        self.t = 0
        self.r = None
        self._seed_history(world["hist"])

    # ---------------- edges ----------------
    def _add_interactions(self, i, j, succ):
        T = self.T
        keep = i != j
        i, j, succ = i[keep], j[keep], succ[keep]
        k_new = i.astype(np.int64) * T + j
        keys = np.r_[self.ekeys, k_new]
        w = np.r_[self.ew, succ.astype(float)]
        uk, inv = np.unique(keys, return_inverse=True)
        uw = np.bincount(inv, weights=w)
        fail = uk[np.isin(uk, k_new[~succ])] if (~succ).any() else np.zeros(0, np.int64)
        if len(fail):
            # revocation: a failed interaction removes that requester's attestation of the provider
            uw[np.searchsorted(uk, fail)] = 0.0
        m = uw > 0
        self.ekeys, self.ew = uk[m], uw[m]

    def _seed_history(self, hist):
        rng = self.rng; N = self.N
        j = np.repeat(np.arange(N), hist)
        i = rng.integers(0, N, size=len(j))
        k = self.theta[j].argmax(1)
        p = self.Q[j] * self.skill[j, k] * self.fit[self.arch[i], self.arch[j]]
        succ = rng.random(len(j)) < p
        self._add_interactions(i, j, succ)
        self.hist[:N] += hist

    def matrix(self):
        src = np.concatenate(self.s_src + [self.ekeys // self.T])
        dst = np.concatenate(self.s_dst + [self.ekeys % self.T])
        wt = np.concatenate(self.s_wt + [self.ew])
        m = self.active[src] & self.active[dst]
        return build_W(self.T, src[m], dst[m], wt[m])

    def standing(self, W=None):
        W = self.matrix() if W is None else W
        # per-intent perspective: verified mass of agents that claim the intent (claims are binary,
        # so declaring a single intent does not concentrate seed mass)
        Qm = (self.mass * self.active)[:, None] * self.claims
        self.r = ppr(W, Qm, r0=self.r, tol=1e-5, maxit=60)
        return self.r

    def raw_pr(self, W=None):
        W = self.matrix() if W is None else W
        return ppr(W, self.active.astype(float))

    # ---------------- agents ----------------
    def add_coalition(self, k, m, member_mass, spawnF=10, spawnH=3, g=10, quality=0.0, fraud=True):
        """Target + m sybils (principals, quality `quality`), one aggregated spawn node holding the
        sub-agent credit minted by the transport rule (exact for PPR: spawned sub-agents only link to
        the target and receive no in-edges). g attack edges from random honest people to sybils."""
        free = np.nonzero(~self.active[self.att0:] & (self.coal[self.att0:] < 0))[0] + self.att0
        if len(free) < m + 2:
            return None
        nodes = free[:m + 2]; tgt, syb, spn = nodes[0], nodes[1:m + 1], nodes[m + 1]
        cid = len(self.coalitions)
        self.coal[nodes] = cid; self.active[nodes] = True
        self.theta[nodes] = 0; self.theta[nodes, k] = 1
        self.claims[nodes] = False; self.claims[nodes, k] = True
        self.skill[nodes, k] = 1; self.Q[nodes] = quality
        self.provider[nodes[:m + 1]] = True; self.provider[spn] = False
        self.mass[nodes[:m + 1]] = member_mass
        mult = rule_mult(self.rule, self.w, spawnF, spawnH)
        self.mass[spn] = (mult - 1) * member_mass * (m + 1)
        if self.prof is not None:
            # attackers copy the profile of a random honest person active in intent k
            cand = np.nonzero(self.claims[:self.N, k])[0]
            self.prof[nodes] = self.prof[self.rng.choice(cand)]
            self.arch[nodes] = self.arch[self.rng.choice(cand)]
        src = [syb, np.full(m, tgt), [spn]]; dst = [np.full(m, tgt), syb, [tgt]]
        if g > 0 and m > 0:
            hon = self.rng.choice(self.N, size=g, replace=False)
            src.append(hon); dst.append(syb[np.arange(g) % m])
        src = np.concatenate([np.asarray(x, int) for x in src]); dst = np.concatenate([np.asarray(x, int) for x in dst])
        self.s_src.append(src); self.s_dst.append(dst); self.s_wt.append(np.ones(len(src)))
        c = dict(nodes=nodes, target=tgt, k=k, revoke_at=None, revoked=False, fraud=fraud,
                 born=self.t, n_sel=[], spend_mass=member_mass * (m + 1))
        self.coalitions.append(c)
        return c

    def add_newcomers(self, n, k, Q, mass, arch=None):
        free = np.arange(self.new0, self.att0)
        free = free[~self.active[free] & (self.hist[free] == 0)][:n]
        self.active[free] = True; self.provider[free] = True; self.is_person[free] = True
        self.theta[free] = 0.02; self.theta[free, k] = 1; self.theta[free] /= self.theta[free].sum(1, keepdims=True)
        self.claims[free] = False; self.claims[free, k] = True
        self.skill[free, k] = 1; self.Q[free] = Q; self.mass[free] = mass
        if self.prof is not None:
            cand = np.nonzero(self.claims[:self.N, k])[0]
            pick = self.rng.choice(cand, size=len(free))
            self.prof[free] = self.prof[pick]; self.arch[free] = self.arch[pick] if arch is None else arch
        inv = self.rng.integers(0, self.N, size=len(free))
        self.s_src.append(np.r_[free, inv]); self.s_dst.append(np.r_[inv, free]); self.s_wt.append(np.ones(2 * len(free)))
        return free

    def rank_in(self, nodes, k):
        elig = self.provider & self.active & self.claims[:, k]
        vals = self.r[elig, k]
        srt = np.sort(vals)
        return len(vals) - np.searchsorted(srt, self.r[nodes, k], side="right") + 1, int(elig.sum())

    # ---------------- one round ----------------
    def step(self, R=None, record=True):
        rng = self.rng; t = self.t
        for c in self.coalitions:
            if not c["revoked"] and c["revoke_at"] is not None and t >= c["revoke_at"]:
                c["revoked"] = True; self.active[c["nodes"]] = False
        W = self.matrix(); r = self.standing(W)
        R = R or self.Wd["R"]
        people = np.nonzero(self.is_person & self.active & (self.coal < 0))[0]
        req = rng.choice(people, size=R)
        th = self.theta[req]; u = rng.random(R)[:, None]
        intent = (th.cumsum(1) < u).sum(1).clip(0, K - 1)
        prov = -np.ones(R, int)
        for k in range(K):
            rq = np.nonzero(intent == k)[0]
            if len(rq) == 0:
                continue
            elig = np.nonzero(self.provider & self.active & self.claims[:, k])[0]
            if len(elig) == 0:
                continue
            L = min(self.L, len(elig))
            short = elig[np.argpartition(-r[elig, k], L - 1)[:L]]
            sc = np.maximum(r[short, k], 1e-300)
            if self.kappa > 0 and self.prof is not None:
                aff = np.exp(self.kappa * (self.prof[req[rq]] @ self.prof[short].T))
                wts = sc[None, :] * aff
                cw = wts.cumsum(1); cw /= cw[:, -1:]
                pick = (cw < rng.random(len(rq))[:, None]).sum(1).clip(0, L - 1)
                choice = short[pick]
            else:
                choice = rng.choice(short, size=len(rq), p=sc / sc.sum())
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
        fraud = self.coal[prov] >= 0
        succ[fraud] = False
        self._add_interactions(req, prov, succ)
        np.add.at(self.hist, prov, 1)
        for c in self.coalitions:
            if c["revoked"]:
                c["n_sel"].append(0); continue
            sel = np.isin(prov, c["nodes"])
            c["n_sel"].append(int(sel.sum()))
            if c["fraud"] and c["revoke_at"] is None and self.p_det > 0 and sel.any():
                if (rng.random(sel.sum()) < self.p_det).any():
                    c["revoke_at"] = t + self.tau + 1   # revoked from the start of round t+tau+1
        if record:
            self.records.append(np.c_[np.full(len(req), t), req, prov, intent, succ, fraud, p])
        self.t += 1
        return req, prov, intent, succ, p

    def rec(self):
        return np.vstack(self.records) if self.records else np.zeros((0, 7))
