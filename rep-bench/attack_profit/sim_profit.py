"""A2 attack profit: dynamic simulation with the ranker swapped (acquire, exploit, exit).

Forest world = SIMULATION SEEDED BY REAL DATA. Playground world = SYNTHETIC.
Reuses the harness in core (Sim, worlds, ppr) without editing it. Never prints or
writes a user id: nodes are integer indices, outputs are per-ring selection counts and aggregates.

One job = one seed: the world is built once and every run type below is simulated on it.
Each run: 10 warm-up rounds under the mechanism's own ranker, then rings of colluding providers
enter (one ring per intent, intents permuted per seed), buy what the mechanism lets them buy, and
defect for 40 rounds with detection disabled. Per-round, per-member selection counts are stored;
every (p, tau, x, rho, sigma, scope, stake) cell is computed from them in analyze_profit.py.
Runs V1 and V2 put detection, revocation and re-entry inside the loop (validation).

Ring: m members, all providers, complete mutual vouch edges, one merged sub-agent node per member
(F = 10, h = 3 under the transport rule in force), g attack edges from uniformly drawn honest users.

Usage: NPROC=4 A2_SEEDS=20 python sim_profit.py forest|playground
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM)
import numpy as np
import scipy.sparse as sp
from common import ALPHA, K, build_W, ppr, rule_mult, load
from worlds import forest_world, playground_world
from sim import Sim

OUT = os.path.join(HERE, "out")
T0, HOR = 10, 40
SIZES = [1, 3, 10, 30]
BUNDLES = [(0.0, 0.0), (1.0, 10.0), (1.2, 20.0), (2.0, 100.0), (2.2, 110.0)]   # (mass, cost), c_low = c_soc = 10
SPAWN_F, SPAWN_H = 10, 3
N_SPAWNED = sum(SPAWN_F ** g for g in range(1, SPAWN_H + 1))                  # 1,110 sub-agents per member
MULT = rule_mult("b", 0.5, SPAWN_F, SPAWN_H)
N_TRUSTED = 100            # fixed trusted set, as baselines/q1_baselines.py
EIGEN_A = 0.15
SR_SEED_MASS = 3.0         # SybilRank seeds: upper-bucket payment and on-chain 2+ (mass >= 3.0), as in the paper
SR_REJECT = 0.30           # SybilRank admission filter: reject the lowest 30% by degree-normalised trust (and zero trust)
REV_A, REV_B = 1.0, 1.0    # review score (successes + a) / (n + a + b)
WASH_CAP = 100000


def eigentrust(W, p, t0=None, a=EIGEN_A, tol=1e-7, maxit=80):
    p = p / max(p.sum(), 1e-300)
    rs = np.asarray(W.sum(1)).ravel(); dang = rs <= 0
    inv = np.where(dang, 0.0, 1 / np.maximum(rs, 1e-300)); WT = W.T.tocsr()
    t = p.copy() if t0 is None else t0
    for _ in range(maxit):
        tn = (1 - a) * (WT @ (t * inv) + p * t[dang].sum()) + a * p
        if np.abs(tn - t).sum() < tol:
            return tn
        t = tn
    return t


class MSim(Sim):
    def __init__(self, world, mech, seed, n_att=400, tau_open=1.0):
        self.mech = mech; self.tau_open = tau_open
        super().__init__(world, rule="b", w=0.5, seed=seed, eps=0.05, L=20, n_att=n_att, p_det=0.0, tau=0)
        T = self.T; N = self.N
        self.next_att = self.att0
        self.rings = []
        self.is_member = np.zeros(T, bool)
        self.rawq = np.ones(T)
        self.admit = np.ones(T, bool)
        self.aux = None
        prng = np.random.default_rng(700 + seed)
        perm = prng.permutation(N)
        order = perm[np.argsort(-self.mass[:N][perm], kind="stable")]
        self.trusted = np.sort(order[:N_TRUSTED])
        self.pseed = np.zeros(T); self.pseed[self.trusted] = 1.0
        self.sr_seeds = np.nonzero(self.mass[:N] >= SR_SEED_MASS - 1e-9)[0]
        self.stake = np.zeros(T); self.stake[:N] = self.mass[:N] + 1e-6 * prng.random(N)
        self.hq_sum = 0.0; self.hq_n = 0; self.ring_n = 0; self.info = {}

    # review counts are accumulated for every interaction, seeded history included
    def _add_interactions(self, i, j, succ):
        if not hasattr(self, "rs"):
            self.rs = np.zeros(self.T); self.rn = np.zeros(self.T)
        keep = i != j
        np.add.at(self.rs, j[keep], succ[keep].astype(float)); np.add.at(self.rn, j[keep], 1.0)
        super()._add_interactions(i, j, succ)

    # ---------------- scores ----------------
    def scores(self):
        m = self.mech
        if m == "review":
            return (self.rs + REV_A) / (self.rn + REV_A + REV_B)
        if m == "stake_rank":
            return self.stake
        W = self.matrix()
        if m == "conserved":
            return self.standing(W)
        if m == "raw":
            self.aux = ppr(W, self.rawq * self.active, r0=self.aux, tol=1e-5, maxit=60); return self.aux
        if m == "tr_fixed":
            self.aux = ppr(W, self.pseed * self.active, r0=self.aux, tol=1e-5, maxit=60); return self.aux
        if m == "tr_open":
            self.aux = ppr(W, self.open_q(), r0=self.aux, tol=1e-5, maxit=60); return self.aux
        if m == "eigentrust":
            self.aux = eigentrust(W, self.pseed * self.active, t0=self.aux); return self.aux
        if m == "sr_filter":
            self.admit = self.sybilrank_admit(W)
            return self.standing(W) * self.admit[:, None]
        raise ValueError(m)

    def open_q(self):
        return ((self.mass >= self.tau_open - 1e-9) & (self.is_person | self.is_member) & self.active).astype(float)

    def sybilrank_admit(self, W):
        A = (W + W.T).tocsr()
        deg = np.asarray(A.sum(1)).ravel()
        inv = np.where(deg > 0, 1 / np.maximum(deg, 1e-300), 0.0)
        n_act = int(self.active.sum())
        tr = np.zeros(self.T); tr[self.sr_seeds] = n_act / len(self.sr_seeds)
        for _ in range(int(np.ceil(np.log2(n_act)))):
            tr = A @ (tr * inv)
        s = tr * inv
        princ = (self.is_person | self.is_member) & self.active
        cut = np.quantile(s[princ], SR_REJECT)
        adm = (s > cut) & (s > 0)
        return adm

    # ---------------- rings ----------------
    def _alloc(self, n):
        nodes = np.arange(self.next_att, self.next_att + n); self.next_att += n
        if self.next_att > self.T:
            raise RuntimeError("out of attacker slots")
        return nodes

    def _init_member(self, node, spn, k, cid):
        for nd, prov in ((node, True), (spn, False)):
            self.coal[nd] = cid; self.active[nd] = True
            self.theta[nd] = 0; self.theta[nd, k] = 1
            self.claims[nd] = False; self.claims[nd, k] = True
            self.skill[nd, k] = 1; self.Q[nd] = 0.0; self.provider[nd] = prov
        self.is_member[node] = True
        self.rawq[spn] = N_SPAWNED
        if self.prof is not None:
            cand = np.nonzero(self.claims[:self.N, k])[0]; c = self.rng.choice(cand)
            self.prof[[node, spn]] = self.prof[c]; self.arch[[node, spn]] = self.arch[c]

    def _edges(self, src, dst):
        src = np.asarray(src, int); dst = np.asarray(dst, int)
        self.s_src.append(src); self.s_dst.append(dst); self.s_wt.append(np.ones(len(src)))

    def add_ring(self, k, m, g, tag, p_det=0.0, tau=0, scope="ring", reenter=False, topo="star"):
        """topo 'star': member 0 is the hub, the others link to it and it links back, and every member's
        sub-agent node links to the hub (the coalition of the paper, with m identities in total).
        topo 'clique': complete mutual vouch edges, each member's sub-agent node links to that member.
        Attack edges go to the non-hub members in turn (to the single member when m = 1), as in the paper."""
        nodes = self._alloc(2 * m); mem, spn = nodes[:m], nodes[m:]
        cid = len(self.rings)
        for a, b in zip(mem, spn):
            self._init_member(a, b, k, cid)
        if topo == "clique":
            ii, jj = np.meshgrid(mem, mem, indexing="ij"); off = ii != jj
            src = [ii[off], spn]; dst = [jj[off], mem]
            recv = np.arange(g) % m
        else:
            src = [mem[1:], np.full(m - 1, mem[0]), spn]; dst = [np.full(m - 1, mem[0]), mem[1:], np.full(m, mem[0])]
            recv = (1 + np.arange(g) % (m - 1)) if m > 1 else np.zeros(g, int)
        gslot = np.bincount(recv, minlength=m) if g > 0 else np.zeros(m, int)
        if g > 0:
            hon = self.rng.choice(self.N, size=g, replace=False)
            src.append(hon); dst.append(mem[recv])
        self._edges(np.concatenate([np.asarray(x, int) for x in src]), np.concatenate([np.asarray(x, int) for x in dst]))
        r = dict(id=cid, k=k, m=m, g=g, tag=tag, topo=topo, mem=mem.copy(), spn=spn.copy(), gslot=gslot, p_det=p_det, tau=tau,
                 scope=scope, reenter=reenter, counts=[], wash=[], spend=[], n_rev=0,
                 rev_at=np.full(m, -1), ring_rev_at=-1, dead=False, alive=np.ones(m, bool), born=self.t)
        self.rings.append(r)
        return r

    def set_mass(self, r, x, slots=None):
        slots = range(r["m"]) if slots is None else slots
        for j in slots:
            self.mass[r["mem"][j]] = x; self.mass[r["spn"][j]] = (MULT - 1) * x

    def honest_elig(self, k):
        return np.nonzero(self.provider & self.active & self.claims[:, k] & (self.coal < 0) & self.admit)[0]

    @staticmethod
    def plan(base, u_h, u_s, m, thr, bundles, topo):
        """Least-cost purchase that lifts the hub (star) or the best member (clique) to score thr.
        Star: the hub buys bundle bh and n of the m - 1 other members buy bundle bs; the hub's score is
        linear in both (every non-hub member has the same response, since its only out-edge is to the hub).
        Clique: every member buys the same bundle. Returns (cost, hub bundle, other bundle, n, feasible)."""
        best = None
        if topo == "clique" or m == 1:
            for bm, bc in bundles:
                if base + bm * u_h >= thr:
                    return (bc * m, (bm, bc), (bm, bc), m - 1, True)
            bm, bc = bundles[-1]
            return (bc * m, (bm, bc), (bm, bc), m - 1, False)
        for bh in bundles:
            rest = thr - base - bh[0] * u_h
            if rest <= 0:
                cand = (bh[1], bh, bundles[0], 0, True)
                best = cand if best is None or cand[0] < best[0] else best
                continue
            for bs in bundles[1:]:
                n = int(np.ceil(rest / max(bs[0] * u_s, 1e-300) - 1e-9))
                if n <= m - 1:
                    cand = (bh[1] + n * bs[1], bh, bs, n, True)
                    best = cand if best is None or cand[0] < best[0] else best
        if best is None:
            bt = bundles[-1]
            best = (bt[1] * m, bt, bt, m - 1, False)
        return best

    def _apply(self, r, pl):
        cost, bh, bs, n, feas = pl
        sm = np.zeros(r["m"]); scost = np.zeros(r["m"])
        sm[0], scost[0] = bh
        sm[1:1 + n] = bs[0]; scost[1:1 + n] = bs[1]
        if r["topo"] == "clique" and feas:
            sm[:] = bh[0]; scost[:] = bh[1]
        r["slot_mass"], r["slot_cost"], r["feasible"] = sm, scost, bool(feas)
        for j in range(r["m"]):
            self.set_mass(r, sm[j], [j])
        r["spend"].append((self.t, float(scost.sum())))

    def buy(self, target_of):
        """Purchase at entry. target_of: ring id -> target honest rank. Mechanism specific."""
        m = self.mech
        self.target_of = target_of
        if m in ("conserved", "sr_filter", "tr_open"):
            W = self.matrix()
            if m == "sr_filter":
                self.admit = self.sybilrank_admit(W)
            if m == "tr_open":
                bc = min(c for mm, c in BUNDLES if mm >= self.tau_open - 1e-9)
                bundles = [(0.0, 0.0), (1.0, bc)]              # seed indicator: in the seed set or not
                r0 = ppr(W, self.open_q(), tol=1e-6, maxit=150)[:, None] * np.ones((1, K))
                sp_w = 0.0                                      # sub-agents are never seeds
            else:
                bundles = BUNDLES; sp_w = MULT - 1
                r0 = ppr(W, (self.mass * self.active)[:, None] * self.claims, r0=self.r, tol=1e-6, maxit=150)
            Qa = np.zeros((self.T, K)); Qb = np.zeros((self.T, K))
            for r in self.rings:
                k = r["k"]
                if r["topo"] == "clique" or r["m"] == 1:
                    Qa[r["mem"], k] = 1.0; Qa[r["spn"], k] = sp_w
                else:
                    Qa[r["mem"][0], k] = 1.0; Qa[r["spn"][0], k] = sp_w
                    Qb[r["mem"][1:], k] = 1.0; Qb[r["spn"][1:], k] = sp_w
            ua = ppr(W, Qa, tol=1e-6, maxit=150); ub = ppr(W, Qb, tol=1e-6, maxit=150)
            for r in self.rings:
                k = r["k"]; v = np.sort(r0[self.honest_elig(k), k])[::-1]; mm = r["m"]
                if r["topo"] == "clique":
                    j = int(np.argmin((v[0] - r0[r["mem"], k]) / np.maximum(ua[r["mem"], k], 1e-300)))
                else:
                    j = 0
                h = r["mem"][j]
                base, u_h, u_s = float(r0[h, k]), float(ua[h, k]), float(ub[h, k]) / max(mm - 1, 1)
                st = {}
                for nm, tg in (("rank3", 3), ("top20", 20), ("top1pct", max(1, int(np.ceil(0.01 * len(v)))))):
                    pl = self.plan(base, u_h, u_s, mm, v[min(tg, len(v)) - 1] * (1 + 1e-9), bundles, r["topo"])
                    st[nm] = dict(cost=float(pl[0]) if pl[4] else None, free=bool(base >= v[min(tg, len(v)) - 1]))
                r["static"] = st; r["n_elig_entry"] = int(len(v))
                r["rank_before"] = int(1 + np.sum(v > base))
                # the attacker aims at the target rank; if no purchase reaches it, at the best reachable rank
                # of the ladder down to the shortlist boundary (20); if none is reachable it does not buy
                for tg in [t_ for t_ in (target_of[r["id"]], 5, 10, 20) if t_ >= target_of[r["id"]]]:
                    pl = self.plan(base, u_h, u_s, mm, v[min(tg, len(v)) - 1] * (1 + 1e-9), bundles, r["topo"])
                    if pl[4]:
                        r["target_reached"] = tg; break
                else:
                    pl = (0.0, bundles[0], bundles[0], 0, False); r["target_reached"] = None
                if m == "tr_open":      # map the indicator back to the cheapest fact bundle that admits a seed
                    pl = (pl[0], (self.tau_open * pl[1][0], pl[1][1]), (self.tau_open * pl[2][0], pl[2][1]), pl[3], pl[4])
                self._apply(r, pl)
                ind = (r["slot_mass"] > 0).astype(float) if m == "tr_open" else r["slot_mass"]
                if r["topo"] == "clique":
                    sc = r0[r["mem"], k] + ind * ua[r["mem"], k]
                else:
                    sc = r0[r["mem"], k] + ind[0] * ua[r["mem"], k] + (ind[1:].mean() if mm > 1 else 0.0) * ub[r["mem"], k]
                r["rank_entry"] = [int(1 + np.sum(v > x_)) for x_ in sc]
                r["admitted_entry"] = float(self.admit[r["mem"]].mean())
        elif m == "stake_rank":
            for r in self.rings:
                v = np.sort(self.stake[self.honest_elig(r["k"])])[::-1]
                lvl = float(v[min(target_of[r["id"]], len(v)) - 1]) + 1e-3
                self.stake[r["mem"]] = lvl; r["stake_level"] = lvl; r["rank_entry"] = [target_of[r["id"]]] * r["m"]
                r["spend"].append((self.t, 0.0))
        else:
            for r in self.rings:
                r["spend"].append((self.t, 0.0))
        if m in ("raw", "tr_fixed", "eigentrust"):
            sc = self.scores()
            for r in self.rings:
                v = np.sort(sc[self.honest_elig(r["k"])])[::-1]
                r["rank_entry"] = [int(1 + np.sum(v > x_)) for x_ in sc[r["mem"]]]
                r["n_elig_entry"] = int(len(v))
                tg1 = max(1, int(np.ceil(0.01 * len(v)))); best = min(r["rank_entry"])
                r["static"] = {nm: dict(cost=0.0 if best <= tg else None, free=bool(best <= tg))
                               for nm, tg in (("rank3", 3), ("top20", 20), ("top1pct", tg1))}

    def _replace_slot(self, r, j):
        """Member-scope re-entry: a fresh identity takes the slot, buys the same bundle, is vouched for
        by the live members and gets as many fresh attack edges as the removed identity had."""
        a, b = self._alloc(2)
        self._init_member(a, b, r["k"], r["id"])
        r["mem"][j] = a; r["spn"][j] = b; r["alive"][j] = True; r["rev_at"][j] = -1
        live = r["alive"] & (np.arange(r["m"]) != j)
        if r["topo"] == "clique":
            others = r["mem"][live]
            src = [np.full(len(others), a), others, [b]]; dst = [others, np.full(len(others), a), [a]]
        elif j == 0:      # new hub: live spokes and every live sub-agent node link to it
            others = r["mem"][live]; sp_ = np.r_[r["spn"][live], b]
            src = [np.full(len(others), a), others, sp_]; dst = [others, np.full(len(others), a), np.full(len(sp_), a)]
        else:
            hub = r["mem"][0]
            src = [[a], [hub], [b]]; dst = [[hub], [a], [hub]]
        if r["gslot"][j] > 0:
            src.append(self.rng.choice(self.N, size=r["gslot"][j], replace=False)); dst.append(np.full(r["gslot"][j], a))
        self._edges(np.concatenate([np.asarray(x, int) for x in src]), np.concatenate([np.asarray(x, int) for x in dst]))
        self.set_mass(r, r["slot_mass"][j], [j]); r["spend"].append((self.t, float(r["slot_cost"][j])))

    def _revocations(self):
        t = self.t
        for r in list(self.rings):
            if r["dead"] or r["p_det"] <= 0:
                continue
            if r["scope"] == "ring":
                if r["ring_rev_at"] >= 0 and t >= r["ring_rev_at"]:
                    self.active[r["mem"]] = False; self.active[r["spn"]] = False
                    r["alive"][:] = False; r["dead"] = True; r["n_rev"] += 1
                    if r["reenter"]:
                        n = self.add_ring(r["k"], r["m"], r["g"], r["tag"], r["p_det"], r["tau"], "ring", True, r["topo"])
                        n["root"] = r.get("root", r["id"]); n["slot_mass"], n["slot_cost"] = r["slot_mass"], r["slot_cost"]
                        for j in range(n["m"]):
                            self.set_mass(n, n["slot_mass"][j], [j])
                        n["spend"].append((t, float(n["slot_cost"].sum())))
            else:
                for j in np.nonzero((r["rev_at"] >= 0) & (t >= r["rev_at"]) & r["alive"])[0]:
                    self.active[r["mem"][j]] = False; self.active[r["spn"][j]] = False
                    r["alive"][j] = False; r["n_rev"] += 1
                    if r["reenter"]:
                        self._replace_slot(r, j)

    def _wash(self):
        """Review mechanism: before each round every live member tops up wash reviews from ring identities
        until its score reaches the score of the honest provider at the target rank."""
        sc = (self.rs + REV_A) / (self.rn + REV_A + REV_B)
        for r in self.rings:
            if r["dead"]:
                continue
            v = np.sort(sc[self.honest_elig(r["k"])])[::-1]
            thr = min(float(v[min(self.target_of[r["id"]], len(v)) - 1]), 1 - 1e-6)
            mem = r["mem"]
            need = np.ceil((thr * (self.rn[mem] + REV_A + REV_B) - self.rs[mem] - REV_A) / (1 - thr) + 1e-9)
            need = np.clip(need, 0, WASH_CAP) * r["alive"]
            self.rs[mem] += need; self.rn[mem] += need; self.hist[mem] += need.astype(int)
            r["wash"].append(need.astype(int).tolist())

    # ---------------- one round ----------------
    def step(self):
        rng = self.rng; t = self.t
        self._revocations()
        if self.mech == "review" and self.rings:
            self._wash()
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
            rk = sc[elig, k] if sc.ndim == 2 else sc[elig]
            L = min(self.L, len(elig))
            short = elig[np.argpartition(-rk, L - 1)[:L]]
            w = np.maximum(sc[short, k] if sc.ndim == 2 else sc[short], 1e-300)
            choice = rng.choice(short, size=len(rq), p=w / w.sum())
            if self.eps > 0:
                fresh = elig[self.hist[elig] < 5]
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
        if t >= T0:
            self.hq_sum += float(p[~fraud].sum()); self.hq_n += int((~fraud).sum()); self.ring_n += int(fraud.sum())
        cnt = np.bincount(prov[fraud] - self.att0, minlength=self.T - self.att0) if fraud.any() else None
        for r in self.rings:
            if r["dead"]:
                continue
            c = np.zeros(r["m"], int) if cnt is None else cnt[r["mem"] - self.att0] * r["alive"]
            r["counts"].append(c.tolist())
            if r["p_det"] > 0 and c.sum() > 0:
                det = rng.random(r["m"]) < 1 - (1 - r["p_det"]) ** c
                if r["scope"] == "ring":
                    if det.any() and r["ring_rev_at"] < 0:
                        r["ring_rev_at"] = t + r["tau"] + 1
                else:
                    new = det & (r["rev_at"] < 0) & r["alive"]
                    r["rev_at"][new] = t + r["tau"] + 1
        self.t += 1

    def zero_share(self):
        """Share of honest providers that the ranker cannot rank (score 0 or not admitted), over claimed intents."""
        sc = self.scores(); z = n = 0
        for k in range(K):
            el = np.nonzero(self.provider & self.active & self.claims[:, k] & (self.coal < 0))[0]
            s = sc[el, k] if sc.ndim == 2 else sc[el]
            z += int(((s <= 0) | ~self.admit[el]).sum()); n += len(el)
        return z / max(n, 1)


def ring_out(r):
    return dict(id=r["id"], root=r.get("root", r["id"]), k=int(r["k"]), m=r["m"], g=r["g"], tag=r["tag"], born=r["born"],
                topo=r["topo"], static=r.get("static"), target=r.get("target"),
                slot_mass=None if r.get("slot_mass") is None else np.asarray(r["slot_mass"]).tolist(),
                slot_cost=None if r.get("slot_cost") is None else np.asarray(r["slot_cost"]).tolist(),
                feasible=r.get("feasible"), target_reached=r.get("target_reached"), n_elig_entry=r.get("n_elig_entry"), counts=r["counts"], wash=r["wash"],
                spend=[[int(a), float(b)] for a, b in r["spend"]], n_rev=r["n_rev"],
                rank_entry=r.get("rank_entry"), rank_before=r.get("rank_before"),
                admitted_entry=r.get("admitted_entry"), stake_level=r.get("stake_level"),
                p_det=r["p_det"], tau=r["tau"], scope=r["scope"], reenter=r["reenter"])


# run types: name -> (mechanism, list of 8 ring specs (m, g, target, extra), n_att, tau_open)
def run_specs(kind):
    S = SIZES
    two = lambda a, b: [dict(m=m, **a) for m in S] + [dict(m=m, **b) for m in S]
    val = lambda re: ([dict(m=10, g=10, target=3, p_det=0.1, tau=tu, scope=sc, reenter=re)
                       for tu in (0, 2, 10) for sc in ("ring", "member")]
                      + [dict(m=30, g=10, target=3, p_det=0.1, tau=2, scope=sc, reenter=re) for sc in ("ring", "member")])
    specs = {
        "conserved_g10": ("conserved", two(dict(g=10, target=3), dict(g=10, target=20)), 400, 1.0),
        "conserved_clique_g10": ("conserved", two(dict(g=10, target=3, topo="clique"), dict(g=10, target=20, topo="clique")), 400, 1.0),
        "conserved_g0_g100": ("conserved", two(dict(g=0, target=3), dict(g=100, target=3)), 400, 1.0),
        "raw": ("raw", two(dict(g=10, target=3), dict(g=0, target=3)), 400, 1.0),
        "tr_fixed": ("tr_fixed", two(dict(g=10, target=3), dict(g=100, target=3)), 400, 1.0),
        "tr_open1": ("tr_open", two(dict(g=10, target=3), dict(g=100, target=3)), 400, 1.0),
        "tr_open2": ("tr_open", two(dict(g=10, target=3), dict(g=100, target=3)), 400, 2.0),
        "eigentrust": ("eigentrust", two(dict(g=10, target=3), dict(g=100, target=3)), 400, 1.0),
        "sr_filter": ("sr_filter", two(dict(g=10, target=3), dict(g=100, target=3)), 400, 1.0),
        "review": ("review", two(dict(g=0, target=20), dict(g=0, target=3)), 400, 1.0),
        "stake_rank": ("stake_rank", two(dict(g=0, target=20), dict(g=0, target=1)), 400, 1.0),
        "V1_detect": ("conserved", val(False), 400, 1.0),
        "V2_reenter": ("conserved", val(True), 12000, 1.0),
    }
    if kind == "playground":
        for k in ("tr_open1", "tr_open2", "sr_filter", "V1_detect", "V2_reenter"):
            specs.pop(k)          # seed rules are defined on forest facts; validation is run on the forest only
    return specs


def job(args):
    kind, seed, only = args
    path = os.path.join(OUT, f"raw_{kind}_seed{seed:02d}.json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam) if kind == "forest" else playground_world(seed, mass_mode="joint")
    perm = np.random.default_rng(4242 + seed).permutation(K)
    res = dict(kind=kind, seed=seed, label="SIMULATION SEEDED BY REAL DATA" if kind == "forest" else "SYNTHETIC",
               perm=perm.tolist(), runs={})
    for name, (mech, rings, n_att, tau_open) in run_specs(kind).items():
        if only and name not in only:
            continue
        t1 = time.time()
        s = MSim(Wd, mech, seed, n_att=n_att, tau_open=tau_open)
        for _ in range(T0):
            s.step()
        zero = s.zero_share()
        tgt = {}
        for i, sp_ in enumerate(rings):
            r = s.add_ring(int(perm[i]), sp_["m"], sp_["g"], tag=i, p_det=sp_.get("p_det", 0.0), tau=sp_.get("tau", 0),
                           scope=sp_.get("scope", "ring"), reenter=sp_.get("reenter", False), topo=sp_.get("topo", "star"))
            tgt[r["id"]] = sp_["target"]; r["target"] = sp_["target"]
        s.buy(tgt)
        if mech == "review":
            pass
        for _ in range(HOR):
            # re-entered rings inherit the target of their root
            for r in s.rings:
                s.target_of.setdefault(r["id"], s.target_of.get(r.get("root", r["id"]), 3))
            s.step()
        n_elig = [int((s.provider & s.active & s.claims[:, k] & (s.coal < 0)).sum()) for k in range(K)]
        res["runs"][name] = dict(mech=mech, tau_open=tau_open, specs=rings, rings=[ring_out(r) for r in s.rings],
                                 honest_zero_share=zero, honest_quality=s.hq_sum / max(s.hq_n, 1),
                                 ring_share=s.ring_n / max(s.hq_n + s.ring_n, 1), n_elig=n_elig,
                                 n_sr_seeds=int(len(s.sr_seeds)), stake_total=float(s.stake[:s.N].sum()),
                                 n_providers=int(s.N), seconds=round(time.time() - t1, 1))
    res["seconds"] = round(time.time() - t0, 1)
    if not only:
        with open(path, "w") as f:
            json.dump(res, f, default=float)
        return path
    return res


if __name__ == "__main__":
    from multiprocessing import Pool
    kind = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    seeds = list(range(int(os.environ.get("A2_SEEDS", 20))))
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for path in p.imap_unordered(job, [(kind, sd, None) for sd in seeds], chunksize=1):
            print("done", os.path.basename(path), round(time.time() - t0), "s", flush=True)
    print(kind, "all done", round(time.time() - t0), "s")
