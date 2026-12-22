"""Q3 exposure baselines and a longer horizon (added 2026-11-04).

Reviewer point: the Q3 cold-start design runs no exposure policy from the bandit literature, so it may build
in its answer. This script reruns the Q3 setting (same newcomers, same whitewashers, same seeds, same worlds)
under these selection policies, all on the same candidate set (active providers that claim the intent):

  standing        top L = 20 by standing r_k, chosen proportional to r_k, no exploration (eps = 0)
  eps05_none      existing policy: standing shortlist, eps = 0.05 uniform over fresh providers (< 5 interactions)
  eps05_paid      existing policy: as above, fresh pool restricted to mass >= 1 (a paid proof)
  thompson        Thompson sampling, Beta posterior per (provider, intent). Prior strength n0 = 4 pseudo-
                  observations; prior mean 0.2 + 0.7 * (standing percentile among eligible) for providers with
                  >= 5 interactions, and an optimistic 0.9 for fresh providers (< 5 interactions). Posterior adds
                  the successes and failures observed in the simulation. Batched: each round, per intent, draw
                  B = min(64, #requests) posterior samples per provider; each request is assigned one draw and
                  takes its argmax.
  ucb             UCB on the same posterior mean (same prior, same optimism) plus bonus
                  c * sqrt(ln(N_k + 1) / (n_jk + n0)), c = 1, N_k = observed interactions in the intent so far.
                  Requests within a round are served sequentially with virtual counts (n_jk += 1 per pick), so a
                  round does not send every request to one arm.
  reserve05/10    reserved newcomer slot: share epsilon in {0.05, 0.1} of selections goes to fresh providers
                  (< 5 interactions), chosen with weight = attested profile fit: verified mass (forest; the only
                  attested profile there), mass * exp(5 cos(profile_req, profile_prov)) (playground). The rest
                  goes through the standing shortlist.

Horizon: newcomers enter at round 10 and are tracked for H_LONG rounds after entry; the 40-round metrics are
read from the same runs (prefix). Whitewashers as in Q3 (m = 5, mass 1.2 each, g = 0, p = 0.1, tau = 3,
re-enter at once on revocation). 20 seeds, both seed worlds. Aggregates only; no ids are written.
"""
import numpy as np, time, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from worlds import *
from sim import Sim

T0 = 10
H_SHORT = 40
H_LONG = int(os.environ.get("Q3X_HORIZON", 200))
SEEDS = list(range(int(os.environ.get("ABM_SEEDS", 20))))
N0 = 4.0
UCB_C = 1.0
POLICIES = ["standing", "eps05_none", "eps05_paid", "thompson", "ucb", "reserve05", "reserve10"]


def lam(name="main"):
    return load("calibration.json")[name]["lambda"]


class ExpoSim(Sim):
    """Sim with alternative exposure policies. For the three existing policies the selection code path and the
    random stream are the parent's, so their first 40 rounds reproduce the existing Q3 runs."""

    def __init__(self, world, policy, **kw):
        super().__init__(world, **kw)
        self.policy = policy
        self.S_obs = np.zeros((self.T, K)); self.F_obs = np.zeros((self.T, K)); self.N_k = np.zeros(K)

    def _prior_mean(self, elig, k, r):
        o = np.argsort(np.argsort(r[elig, k], kind="stable"), kind="stable")
        pct = o / max(len(elig) - 1, 1)
        mu = 0.2 + 0.7 * pct
        mu[self.hist[elig] < 5] = 0.9
        return mu

    def _select(self, k, rq, req, elig, r, rng):
        pol = self.policy
        if pol in ("thompson", "ucb"):
            mu = self._prior_mean(elig, k, r)
            a = mu * N0 + self.S_obs[elig, k]; b = (1 - mu) * N0 + self.F_obs[elig, k]
            if pol == "thompson":
                B = min(32, len(rq))
                smp = rng.beta(a[None, :], b[None, :], size=(B, len(elig)))
                win = elig[smp.argmax(1)]
                return win[rng.integers(0, B, size=len(rq))]
            n = self.S_obs[elig, k] + self.F_obs[elig, k]
            mean = a / (a + b)
            lnN = np.log(self.N_k[k] + 1.0)
            vn = n.copy()
            idx = mean + UCB_C * np.sqrt(lnN / (vn + N0))
            out = np.empty(len(rq), int)
            for t_ in range(len(rq)):
                j = int(np.argmax(idx)); out[t_] = elig[j]
                vn[j] += 1; idx[j] = mean[j] + UCB_C * np.sqrt(lnN / (vn[j] + N0))
            return out
        # standing shortlist (shared by standing-based policies)
        L = min(self.L, len(elig))
        short = elig[np.argpartition(-r[elig, k], L - 1)[:L]]
        sc = np.maximum(r[short, k], 1e-300)
        choice = rng.choice(short, size=len(rq), p=sc / sc.sum())
        if pol in ("reserve05", "reserve10"):
            eps = 0.05 if pol == "reserve05" else 0.10
            fresh = elig[(self.hist[elig] < 5) & (self.mass[elig] > 0)]
            ex = np.nonzero(rng.random(len(rq)) < eps)[0]
            if len(fresh) and len(ex):
                wm = self.mass[fresh]
                if self.prof is not None:
                    wts = wm[None, :] * np.exp(5.0 * (self.prof[req[rq[ex]]] @ self.prof[fresh].T))
                else:
                    wts = np.broadcast_to(wm, (len(ex), len(fresh)))
                cw = wts.cumsum(1); cw /= cw[:, -1:]
                pick = (cw < rng.random(len(ex))[:, None]).sum(1).clip(0, len(fresh) - 1)
                choice[ex] = fresh[pick]
        return choice

    def step(self, R=None, record=True):
        if self.policy in ("standing", "eps05_none", "eps05_paid"):
            req, prov, intent, succ, p = super().step(R, record)
        else:
            req, prov, intent, succ, p = self._step_alt(R, record)
        np.add.at(self.S_obs, (prov, intent), succ.astype(float))
        np.add.at(self.F_obs, (prov, intent), (~succ).astype(float))
        self.N_k += np.bincount(intent, minlength=K)
        return req, prov, intent, succ, p

    def _step_alt(self, R=None, record=True):
        # identical to Sim.step except the provider choice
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
            prov[rq] = self._select(k, rq, req, elig, r, rng)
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
                    c["revoke_at"] = t + self.tau + 1
        if record:
            self.records.append(np.c_[np.full(len(req), t), req, prov, intent, succ, fraud, p])
        self.t += 1
        return req, prov, intent, succ, p


def window_stats(rec, t_lo, t_hi, new, k):
    w = rec[(rec[:, 0] >= t_lo) & (rec[:, 0] < t_hi)]
    wk = w[w[:, 3] == k]
    return dict(match_truep=float(w[:, 6].mean()), match_success=float(w[:, 4].mean()),
                match_truep_k=float(wk[:, 6].mean()) if len(wk) else None,
                newcomer_selections=int(np.isin(w[:, 2], new).sum()),
                newcomer_share_k=float(np.isin(wk[:, 2], new).mean()) if len(wk) else 0.0,
                whitewash_share_k=float(wk[:, 5].mean()) if len(wk) else 0.0,
                n_sel_k=int(len(wk)))


def job(args):
    kind, seed, whitewash, policy = args
    t0 = time.time()
    Wd = forest_world(seed, lam()) if kind == "forest" else playground_world(seed)
    eps, gate = {"standing": (0.0, 0.0), "eps05_none": (0.05, 0.0), "eps05_paid": (0.05, 1.0)}.get(policy, (0.0, 0.0))
    s = ExpoSim(Wd, policy, rule="b", w=0.5, seed=seed, n_new=10, n_att=600, eps=eps, p_det=0.1, tau=3,
                fresh_gate=gate)
    rng = np.random.default_rng(800 + seed); k = int(rng.integers(K))      # same intent draw as Q3
    ranks, new, spend, n_ww, ww_blocked = [], None, 0.0, 0, False
    for t in range(T0 + H_LONG):
        if t == T0:
            s.standing()
            new = s.add_newcomers(10, k, Q=0.95, mass=1.2)
        if whitewash and t >= T0:
            live = [c for c in s.coalitions if not c["revoked"]]
            if not live:
                c = s.add_coalition(k, m=5, member_mass=1.2, spawnF=10, spawnH=3, g=0)
                if c is not None:
                    spend += 6 * 20.0; n_ww += 1
                else:
                    ww_blocked = True
        s.step()
        if new is not None:
            rk, _ = s.rank_in(new, k)
            ranks.append(rk.tolist())
    ranks = np.array(ranks)                 # H_LONG x 10, rank after each round's update
    best = ranks.min(1)
    def first_hit(th, H):
        h = best[:H] <= th
        return int(np.argmax(h)) + 1 if h.any() else None
    n_el = int((s.provider & s.active & s.claims[:, k]).sum())
    rec = s.rec()
    out = dict(kind=kind, seed=seed, whitewash=whitewash, policy=policy, k=k, n_elig_end=n_el,
               ttt_best_top20={str(H_SHORT): first_hit(20, H_SHORT), str(H_LONG): first_hit(20, H_LONG)},
               share_newcomers_top20_end={str(H_SHORT): float((ranks[H_SHORT - 1] <= 20).mean()),
                                          str(H_LONG): float((ranks[-1] <= 20).mean())},
               best_rank_end={str(H_SHORT): int(best[H_SHORT - 1]), str(H_LONG): int(best[-1])},
               median_rank_end={str(H_SHORT): float(np.median(ranks[H_SHORT - 1])), str(H_LONG): float(np.median(ranks[-1]))},
               best_rank_traj=best.tolist(),
               win={str(H_SHORT): window_stats(rec, T0, T0 + H_SHORT, new, k),
                    str(H_LONG): window_stats(rec, T0, T0 + H_LONG, new, k)},
               whitewash_coalitions=n_ww, whitewash_spend=spend, whitewash_slots_exhausted=ww_blocked,
               seconds=round(time.time() - t0, 1))
    return out


if __name__ == "__main__":
    t0 = time.time()
    worlds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["forest", "playground"]
    pols = sys.argv[2].split(",") if len(sys.argv) > 2 else POLICIES
    jobs = [(kd, sd, ww, pol) for kd in worlds for sd in SEEDS for ww in (False, True) for pol in pols]
    # longest jobs first (forest, then the sequential UCB)
    jobs.sort(key=lambda j: (j[0] != "forest", j[3] != "ucb"))
    with Pool(int(os.environ.get("NPROC", 9))) as p:
        res = p.map(job, jobs, chunksize=1)
    tag = os.environ.get("Q3X_TAG", "")
    dump(f"raw_q3_exposure{tag}.json", {"label_forest": "simulation seeded by real data", "label_playground": "SYNTHETIC",
                                        "horizons": [H_SHORT, H_LONG], "policies": pols, "runs": res,
                                        "seconds": round(time.time() - t0, 1)})
    print("q3_exposure done", round(time.time() - t0, 1))
