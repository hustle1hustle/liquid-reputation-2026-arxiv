"""A8 build-then-milk attacker and the Beta reputation baseline. Forest world = SIMULATION SEEDED BY REAL DATA.

Reuses attack_profit/sim_profit.py (MSim) and the harness in core without editing them.
Never prints or writes a user id: nodes are integer indices, outputs are per-ring counts and aggregates.

One job = one seed. For each mechanism: 10 warm-up rounds, then eight hub rings (m = 10, g = 10, one per
intent, intents permuted per seed) enter at round 10 and buy as in A2. A ring with parameter h serves
honestly for h rounds (each of its interactions succeeds with probability q_h and accrues standing or
reviews like any provider's), then defects at full rate. Detection is off inside the loop; every
(p, tau, r) cell is computed from the stored trajectories in analyze_milk.py. The run lasts until 40
rounds after the last defection (100 rounds).

Mechanisms: conserved (standing, conserved transport), review, tr_fixed, sr_filter, beta (Beta
reputation with exponential decay, a = b = 1, half-life 20 rounds). Stake S with ranking by standing is
post-processing of the conserved run. Run 'beta_a2' repeats A2's review-score protocol (ring sizes
1, 3, 10, 30 at target rank 20 and 3, 40 rounds) under the Beta reputation.

A passive detector (it flags, it does not revoke) is tracked in every run for task 3.

Usage: NPROC=3 A8_SEEDS=20 python sim_milk.py          (main runs, out/raw_milk_seedNN.json)
       NPROC=3 A8_SEEDS=20 python sim_milk.py extra    (review and Beta with no wash reviews before defection, out/raw_milkx_seedNN.json)
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
A2 = os.path.normpath(os.path.join(HERE, "..", "attack_profit"))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM); sys.path.insert(0, A2)
import numpy as np
from common import K, load
from worlds import forest_world
from sim_profit import MSim, T0, HOR, SIZES, REV_A, REV_B, WASH_CAP

OUT = os.path.join(HERE, "out")
HALF_LIFE = 20.0
DECAY = 0.5 ** (1.0 / HALF_LIFE)
WIN, WIN_MIN = 20, 5
# (h, q_h): two rings for h = 0 and for q_h = 0.9, one for q_h = 0.5 (replicates are averaged per seed)
MILK = [(0, None), (0, None), (20, 0.5), (20, 0.9), (20, 0.9), (50, 0.5), (50, 0.9), (50, 0.9)]
H_MAX = 50
MECHS = ["conserved", "review", "beta", "tr_fixed", "sr_filter"]
TARGET = {"conserved": 3, "sr_filter": 3, "tr_fixed": 3, "review": 20, "beta": 20}


class BSim(MSim):
    def __init__(self, world, mech, seed, n_att=400):
        super().__init__(world, mech, seed, n_att=n_att)
        T = self.T
        self.ds = self.rs.copy(); self.dn = self.rn.copy()      # decayed counts (seeded history at full weight at t = 0)
        self.defect = np.zeros(T, bool); self.qh = np.zeros(T)
        self.buf = np.full((T, WIN), -1, np.int8); self.bcnt = np.zeros(T, int)
        self.k_n = np.zeros(K); self.k_f = np.zeros(K)
        self.ever_eval = np.zeros(T, bool); self.ever_flag = np.zeros(T, bool)
        self.det_eval = 0; self.det_flag = 0
        self.ring_hon_n = 0
        self.nw = False          # True: no wash reviews before defection (the record is built by honest service alone)

    def _add_interactions(self, i, j, succ):
        if hasattr(self, "ds"):
            keep = i != j
            np.add.at(self.ds, j[keep], succ[keep].astype(float)); np.add.at(self.dn, j[keep], 1.0)
        super()._add_interactions(i, j, succ)

    def scores(self):
        if self.mech == "beta":
            return (self.ds + REV_A) / (self.dn + REV_A + REV_B)
        return super().scores()

    def _wash(self):
        s, n = (self.ds, self.dn) if self.mech == "beta" else (self.rs, self.rn)
        sc = (s + REV_A) / (n + REV_A + REV_B)
        for r in self.rings:
            if self.nw and not r["defected"]:
                r["wash"].append(0); r["thr"].append(None); continue
            v = np.sort(sc[self.honest_elig(r["k"])])[::-1]
            r["thr"].append(float(v[min(self.target_of[r["id"]], len(v)) - 1]))
            thr = min(float(v[min(self.target_of[r["id"]], len(v)) - 1]), 1 - 1e-6)
            mem = r["mem"]
            need = np.ceil((thr * (n[mem] + REV_A + REV_B) - s[mem] - REV_A) / (1 - thr) + 1e-9)
            need = np.clip(need, 0, WASH_CAP)
            s[mem] += need; n[mem] += need; self.hist[mem] += need.astype(int)
            r["wash"].append(int(need.sum()))

    def _detector(self, prov, intent, succ, t):
        order = np.argsort(prov, kind="stable"); ps = prov[order]; fs = (~succ[order]).astype(np.int8)
        uniq, start, cnts = np.unique(ps, return_index=True, return_counts=True)
        within = np.arange(len(ps)) - np.repeat(start, cnts)
        self.buf[ps, (self.bcnt[ps] + within) % WIN] = fs
        self.bcnt[uniq] += cnts
        self.k_n += np.bincount(intent, minlength=K); self.k_f += np.bincount(intent, weights=(~succ).astype(float), minlength=K)
        n = np.minimum(self.bcnt[uniq], WIN)
        fails = (self.buf[uniq] == 1).sum(1)
        lastk = intent[order][start + cnts - 1]
        mu = self.k_f[lastk] / np.maximum(self.k_n[lastk], 1)
        ev = n >= WIN_MIN
        flag = ev & (fails / np.maximum(n, 1) > mu + 2 * np.sqrt(mu * (1 - mu) / np.maximum(n, 1)))
        if t >= T0:
            hon = self.coal[uniq] < 0
            self.det_eval += int((ev & hon).sum()); self.det_flag += int((flag & hon).sum())
            self.ever_eval[uniq[ev & hon]] = True; self.ever_flag[uniq[flag & hon]] = True
        for nd in uniq[flag & (self.coal[uniq] >= 0)]:
            fr = self.rings[self.coal[nd]]["flag_rounds"]
            if not fr or fr[-1] != t:
                fr.append(int(t))

    def step(self):
        rng = self.rng; t = self.t
        if self.mech == "beta":
            self.ds *= DECAY; self.dn *= DECAY
        for r in self.rings:
            if not r["defected"] and t >= r["born"] + r["h"]:
                self.defect[r["mem"]] = True; r["defected"] = True
        if self.mech in ("review", "beta") and self.rings:
            self._wash()
        sc = self.scores()
        for r in self.rings:
            k = r["k"]; el = self.honest_elig(k)
            v = sc[el, k] if sc.ndim == 2 else sc[el]
            ms = sc[r["mem"], k] if sc.ndim == 2 else sc[r["mem"]]
            adm = self.admit[r["mem"]]
            r["admit_traj"].append(float(adm.mean()))
            r["rank_traj"].append(int(1 + np.sum(v > ms[adm].max())) if adm.any() else -1)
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
        ring = self.coal[prov] >= 0
        p[ring] = self.qh[prov[ring]]
        fraud = self.defect[prov]
        succ = rng.random(len(req)) < p
        succ[fraud] = False
        self._add_interactions(req, prov, succ)
        np.add.at(self.hist, prov, 1)
        if t >= T0:
            self.hq_sum += float(p[~ring].sum()); self.hq_n += int((~ring).sum()); self.ring_n += int(fraud.sum())
            self.ring_hon_n += int((ring & ~fraud).sum())
        nat = self.T - self.att0
        cnt = np.bincount(prov[ring] - self.att0, minlength=nat)
        suc = np.bincount(prov[ring & succ] - self.att0, minlength=nat)
        for r in self.rings:
            ix = r["mem"] - self.att0
            r["counts"].append(cnt[ix].tolist()); r["succ"].append(int(suc[ix].sum()))
        self._detector(prov, intent, succ, t)
        self.t += 1


def ring_out(r):
    return dict(tag=r["tag"], k=int(r["k"]), m=r["m"], g=r["g"], h=r["h"], qh=r["qh_val"], target=r["target"], born=r["born"],
                spend=float(sum(b for _, b in r["spend"])),
                slot_cost=None if r.get("slot_cost") is None else np.asarray(r["slot_cost"]).tolist(),
                feasible=r.get("feasible"), target_reached=r.get("target_reached"), rank_before=r.get("rank_before"),
                admitted_entry=r.get("admitted_entry"), counts=r["counts"], succ=r["succ"], wash=r["wash"],
                thr_entry_defect=[r["thr"][0], r["thr"][min(r["h"], len(r["thr"]) - 1)]] if r.get("thr") else None,
                rank_traj=r["rank_traj"], admit_traj=r["admit_traj"], flag_rounds=r["flag_rounds"])


def run(Wd, seed, mech, specs, rounds, perm, nw=False):
    t1 = time.time()
    s = BSim(Wd, mech, seed); s.nw = nw
    for _ in range(T0):
        s.step()
    zero = s.zero_share()
    tgt = {}
    for i, sp_ in enumerate(specs):
        r = s.add_ring(int(perm[i]), sp_["m"], sp_["g"], tag=i)
        r.update(h=sp_["h"], qh_val=sp_["qh"], defected=False, succ=[], rank_traj=[], admit_traj=[], flag_rounds=[], target=sp_["target"])
        r["wash"] = []; r["thr"] = []
        tgt[r["id"]] = sp_["target"]
    s.buy(tgt)
    for r, sp_ in zip(s.rings, specs):
        s.qh[r["mem"]] = 0.0 if sp_["qh"] is None else sp_["qh"]
    for _ in range(rounds):
        s.step()
    hon = np.arange(s.T) < s.N
    ev, fl = s.ever_eval & hon, s.ever_flag & hon
    return dict(mech=mech, rings=[ring_out(r) for r in s.rings], honest_zero_share=zero,
                honest_quality=s.hq_sum / max(s.hq_n, 1), ring_fraud_share=s.ring_n / max(s.hq_n + s.ring_n + s.ring_hon_n, 1),
                detector=dict(honest_evaluations=s.det_eval, honest_flags=s.det_flag, honest_providers_evaluated=int(ev.sum()),
                              honest_providers_ever_flagged=int(fl.sum()),
                              mean_Q_evaluated=float(s.Q[ev].mean()) if ev.any() else None,
                              mean_Q_flagged=float(s.Q[fl].mean()) if fl.any() else None,
                              intent_fail_rate=(s.k_f / np.maximum(s.k_n, 1)).tolist()),
                rounds=rounds, seconds=round(time.time() - t1, 1))


def job_extra(seed):
    """Review score and Beta reputation with no wash reviews in the build phase (wash from defection on)."""
    path = os.path.join(OUT, f"raw_milkx_seed{seed:02d}.json")
    if os.path.exists(path):
        return path
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam)
    perm = np.random.default_rng(4242 + seed).permutation(K)
    res = dict(kind="forest", seed=seed, label="SIMULATION SEEDED BY REAL DATA", perm=perm.tolist(), runs={})
    for mech in ("review", "beta"):
        specs = [dict(m=10, g=10, h=h, qh=q, target=TARGET[mech]) for h, q in MILK]
        res["runs"][mech + "_nw"] = run(Wd, seed, mech, specs, H_MAX + HOR, perm, nw=True)
    with open(path, "w") as f:
        json.dump(res, f, default=float)
    return path


def job(args):
    seed, quick = args
    path = os.path.join(OUT, f"raw_milk_seed{seed:02d}.json")
    if os.path.exists(path) and not quick:
        return path
    t0 = time.time()
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam)
    perm = np.random.default_rng(4242 + seed).permutation(K)
    res = dict(kind="forest", seed=seed, label="SIMULATION SEEDED BY REAL DATA", perm=perm.tolist(), runs={})
    rounds = (H_MAX + HOR) if not quick else quick
    for mech in MECHS:
        specs = [dict(m=10, g=10, h=h, qh=q, target=TARGET[mech]) for h, q in MILK]
        res["runs"][mech] = run(Wd, seed, mech, specs, rounds, perm)
    specs = [dict(m=m, g=0, h=0, qh=None, target=20) for m in SIZES] + [dict(m=m, g=0, h=0, qh=None, target=3) for m in SIZES]
    res["runs"]["beta_a2"] = run(Wd, seed, "beta", specs, HOR if not quick else quick, perm)
    res["seconds"] = round(time.time() - t0, 1)
    if quick:
        return res
    with open(path, "w") as f:
        json.dump(res, f, default=float)
    return path


if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        r = job((0, int(sys.argv[2])))
        for k, v in r["runs"].items():
            print(k, v["seconds"], "s", [(x["h"], x["spend"], x["rank_traj"][:3], int(np.sum(x["counts"])), int(np.sum(x["wash"]))) for x in v["rings"]], v["detector"])
        sys.exit()
    seeds = list(range(int(os.environ.get("A8_SEEDS", 20))))
    t0 = time.time()
    if len(sys.argv) > 1 and sys.argv[1] == "extra":
        with Pool(int(os.environ.get("NPROC", 3))) as p:
            for path in p.imap_unordered(job_extra, seeds, chunksize=1):
                print("done", os.path.basename(path), round(time.time() - t0), "s", flush=True)
        sys.exit()
    with Pool(int(os.environ.get("NPROC", 3))) as p:
        for path in p.imap_unordered(job, [(sd, 0) for sd in seeds], chunksize=1):
            print("done", os.path.basename(path), round(time.time() - t0), "s", flush=True)
    print("all done", round(time.time() - t0), "s")
