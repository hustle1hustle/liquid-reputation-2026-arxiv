"""Q3 regret curves with an oracle reference (added 2026-11-04).

out/raw_q3_exposure.json holds no per-round chosen-provider qualities, so this script reruns the Q3 exposure setting
(q3_exposure.job, same worlds, newcomers, intent draw, seeds 0..9) for the seven exposure policies plus an oracle, and
records per round, after newcomer entry, the regret of every selection.

  oracle   each request goes to the eligible provider with the highest true expected outcome for that request,
           E[success] = Q_j * skill_jk * fit(a_i, a_j) (ground truth; in the forest fit = 1, so this is Q_j * skill_jk),
           never the requester itself. No capacity limit exists in the model, so the oracle may send an intent's
           requests to one provider. Upper reference only: it reads latent quality that no policy observes.

Regret of one selection = max over eligible providers (requester excluded) of E[success] minus E[success] of the
chosen provider, computed on the eligible set of that round (revocations and entries happen before selection, so the
set is the one the policy chose from). Attackers have Q = 0. Regret is computed after the policy's choice and draws
no random numbers, so the seven policies follow the same trajectories as in q3_exposure.py for the same seed.

Newcomer-specific regret, newcomers' intent only: an event is a request whose best option is a newcomer (best newcomer
E[success] >= best E[success] overall); the newcomer regret is the best newcomer's E[success] minus the chosen
provider's on those events. Secondary: the gap max(0, best newcomer - chosen) on every request in the intent (value
lost to not choosing the best newcomer, whether or not a newcomer is the overall best).

Default: 10 seeds, no attackers (Q3R_WHITEWASH=both adds the whitewashing condition, roughly doubling runtime).
Pool size: os.cpu_count() - 1 unless NPROC is set; numeric libraries pinned to one thread. Aggregates only.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, time, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q3_exposure as qx
from q3_exposure import ExpoSim, T0, K

H = int(os.environ.get("Q3X_HORIZON", 200))
SEEDS = list(range(int(os.environ.get("Q3R_SEEDS", min(10, int(os.environ.get("ABM_SEEDS", 10)))))))
POLICIES = qx.POLICIES + ["oracle"]


def _top2(vals, idx):
    """Indices (into idx) of the best and second-best value, and the values."""
    if len(vals) == 1:
        return idx[0], -1, vals[0], -np.inf
    o = np.argpartition(-vals, 1)[:2]
    o = o[np.argsort(-vals[o], kind="stable")]
    return idx[o[0]], idx[o[1]], vals[o[0]], vals[o[1]]


class RegretSim(ExpoSim):
    def __init__(self, world, policy, **kw):
        super().__init__(world, policy, **kw)
        self.newset = np.zeros(self.T, bool)
        self.k_new = None
        self.track = False
        self.log = []          # per round: n_sel, regret_sum, p_sum, best_sum, nc_events, nc_regret, nc_gap, n_k

    def _best_table(self, k):
        """Per archetype: best and second-best eligible provider for intent k (true E[success])."""
        elig = np.nonzero(self.provider & self.active & self.claims[:, k])[0]
        base = self.Q[elig] * self.skill[elig, k]
        A = self.fit.shape[0]
        tab = [_top2(base * self.fit[a, self.arch[elig]], elig) for a in range(A)]
        return elig, base, tab

    def _best_for(self, req, tab):
        a = self.arch[req]
        out_v = np.empty(len(req)); out_j = np.empty(len(req), int)
        for i, (r, aa) in enumerate(zip(req, a)):
            j1, j2, v1, v2 = tab[aa]
            if j1 == r:
                out_j[i], out_v[i] = j2, v2
            else:
                out_j[i], out_v[i] = j1, v1
        return out_j, out_v

    def _select(self, k, rq, req, elig, r, rng):
        if self.policy != "oracle":
            return super()._select(k, rq, req, elig, r, rng)
        _, _, tab = self._best_table(k)
        j, v = self._best_for(req[rq], tab)
        j[j < 0] = req[rq][j < 0]          # no other provider: the request is dropped as self-match
        return j

    def step(self, R=None, record=True):
        out = super().step(R, record)
        if self.track:
            req, prov, intent, succ, p = out
            best = np.empty(len(req)); ncv = np.full(len(req), -np.inf)
            for k in np.unique(intent):
                m = intent == k
                elig, base, tab = self._best_table(k)
                _, best[m] = self._best_for(req[m], tab)
                if k == self.k_new:
                    nm = self.newset[elig]
                    if nm.any():
                        ne = elig[nm]
                        fv = base[nm][None, :] * self.fit[self.arch[req[m]]][:, self.arch[ne]]
                        fv[ne[None, :] == req[m][:, None]] = -np.inf
                        ncv[m] = fv.max(1)
            reg = best - p
            mk = intent == self.k_new
            ev = mk & np.isfinite(ncv) & (ncv >= best - 1e-12)
            gap = np.where(mk & np.isfinite(ncv), np.maximum(ncv - p, 0.0), 0.0)
            self.log.append([len(req), float(reg.sum()), float(p.sum()), float(best.sum()), int(ev.sum()),
                             float((ncv[ev] - p[ev]).sum()), float(gap.sum()), int(mk.sum())])
        return out


def job(args):
    kind, seed, whitewash, policy = args
    t0 = time.time()
    Wd = qx.forest_world(seed, qx.lam()) if kind == "forest" else qx.playground_world(seed)
    eps, gate = {"standing": (0.0, 0.0), "eps05_none": (0.05, 0.0), "eps05_paid": (0.05, 1.0)}.get(policy, (0.0, 0.0))
    s = RegretSim(Wd, policy, rule="b", w=0.5, seed=seed, n_new=10, n_att=600, eps=eps, p_det=0.1, tau=3,
                  fresh_gate=gate)
    rng = np.random.default_rng(800 + seed); k = int(rng.integers(K))      # same intent draw as Q3
    s.k_new = k
    for t in range(T0 + H):
        if t == T0:
            s.standing()
            new = s.add_newcomers(10, k, Q=0.95, mass=1.2)
            s.newset[new] = True; s.track = True
            el = np.nonzero(s.provider & s.active & s.claims[:, k] & ~s.newset)[0]
            bv = s.Q[el] * s.skill[el, k]
            n_el0, n_above0 = int(len(el)), int((bv >= 0.95).sum())
        if whitewash and t >= T0:
            live = [c for c in s.coalitions if not c["revoked"]]
            if not live:
                s.add_coalition(k, m=5, member_mass=1.2, spawnF=10, spawnH=3, g=0)
        s.step()
    L = np.array(s.log)
    return dict(kind=kind, seed=seed, whitewash=whitewash, policy=policy, k=k, n_elig_incumbents_entry=n_el0,
                n_incumbents_ge_newcomer_entry=n_above0,
                n_sel=L[:, 0].astype(int).tolist(), regret=L[:, 1].tolist(), p_sum=L[:, 2].tolist(),
                best_sum=L[:, 3].tolist(), nc_events=L[:, 4].astype(int).tolist(), nc_regret=L[:, 5].tolist(),
                nc_gap=L[:, 6].tolist(), n_k=L[:, 7].astype(int).tolist(), seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    t0 = time.time()
    worlds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["forest", "playground"]
    pols = sys.argv[2].split(",") if len(sys.argv) > 2 else POLICIES
    wws = (False, True) if os.environ.get("Q3R_WHITEWASH", "no") == "both" else (False,)
    jobs = [(kd, sd, ww, pol) for kd in worlds for sd in SEEDS for ww in wws for pol in pols]
    jobs.sort(key=lambda j: (j[0] != "forest", j[3] != "thompson", j[3] == "oracle"))
    nproc = int(os.environ.get("NPROC", max(1, (os.cpu_count() or 2) - 1)))
    with Pool(nproc) as p:
        res = p.map(job, jobs, chunksize=1)
    tag = os.environ.get("Q3X_TAG", "")
    qx.dump(f"raw_q3_regret{tag}.json", {"label_forest": "simulation seeded by real data", "label_playground": "SYNTHETIC",
                                       "horizon": H, "seeds": SEEDS, "whitewash": list(wws), "policies": pols,
                                       "nproc": nproc, "runs": res, "seconds": round(time.time() - t0, 1)})
    print("q3_regret done", round(time.time() - t0, 1), "s, nproc", nproc)
