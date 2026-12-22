"""A10: fresh window and seed count for newcomer discovery (extends lockin/lockin.py, part of Q3).

Design as lockin.py / q3_strict.py: same worlds and seeds, success scale 0.9, ten newcomers 0.05 above the best
eligible incumbent entering one intent after 10 warm-up rounds, mass 1.2, capacity cap (forest 25, synthetic 9),
capacity-capped oracle as the regret reference, history scale psi = 1, 200 rounds after entry.

What varies
  X        fresh window of a newcomer: it is fresh while it has fewer than X interactions since entry (5, 20, inf).
           Incumbents are fresh while they have fewer than 5 (unchanged).
  policy   standing            top 20 by standing (eps = 0; does not read the fresh pool, so one run serves every X)
           reserve eps         share eps of selections to fresh providers with positive seed mass, weighted by mass
                               (times profile fit in the synthetic world); same code and random stream as lockin.py
           thompson            Thompson sampling with the optimistic prior for fresh providers (as tab:q3)
           perf eps            reserved slot whose pool is: fresh, OR posterior mean success in the top decile of the
                               intent. Posterior mean = (1 + successes) / (2 + successes + failures) from the provider's
                               own logged outcomes in the intent since round 0 of the simulation (Beta(1,1) prior).
                               Top decile: posterior mean >= the 0.9 quantile of the posterior means of the eligible
                               providers of the intent (variant "all", primary) or of those with at least one logged
                               outcome (variant "logged", stricter). A provider with no logged outcome never qualifies
                               through the performance clause. Positive mass and mass weights as in reserve.

One job = one (world, seed, policy, eps, X) run from the entry state; one small JSON per job in out/runs/. Finished
jobs are skipped, so the script is resumable. Aggregates only; no ids are written.

Run:  NPROC=4 python freshwindow.py            (all tiers in priority order)
      FW_TIERS=1 FW_HORIZON=20 FW_OUT=out_smoke ... freshwindow.py           (smoke test)
      REP_BENCH_WORLDS=playground FW_TIERS=3 NPROC=2 python -I freshwindow.py   (synthetic half of the paper's table)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, time, json
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.join(HERE, "..", "core")
sys.path.insert(0, ABM)
import q3_exposure as qx
import q3_strict as qs
from common import K

T0 = 10
H = int(os.environ.get("FW_HORIZON", 200))
OUT = os.path.join(HERE, os.environ.get("FW_OUT", "out"))
INF = float("inf")


class FreshSim(qs.StrictSim):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.eps_res = 0.10
        self.variant = "all"
        self.perf_mask = None
        self.pool_log = []            # per live round, newcomers' intent: (pool size, newcomers in pool)

    def _pool(self, elig):
        m = self.fresh(elig)
        if self.policy == "perf" and self.perf_mask is not None:
            m = m | self.perf_mask[elig]
        return elig[m & (self.mass[elig] > 0)]

    def _select_capped(self, k, rq, req, elig, r, rng):
        if self.live and self.policy in ("reserve", "perf"):
            if self.policy == "perf":
                S = self.S_obs[elig, k]; n = S + self.F_obs[elig, k]
                pm = (S + 1.0) / (n + 2.0)
                has = n > 0
                self.perf_mask = np.zeros(self.T, bool)
                if has.any():
                    thr = np.quantile(pm, 0.9) if self.variant == "all" else np.quantile(pm[has], 0.9)
                    self.perf_mask[elig[has & (pm >= thr)]] = True
            if k == self.k_new:
                pool = self._pool(elig)
                self.pool_log.append((len(pool), int(self.is_new[pool].sum())))
        return super()._select_capped(k, rq, req, elig, r, rng)

    def _select(self, k, rq, req, elig, r, rng, cap_left):
        pol = self.policy if self.live else "standing"
        if pol not in ("reserve", "perf"):
            return super()._select(k, rq, req, elig, r, rng, cap_left)
        L = min(self.L, len(elig))
        short = elig[np.argpartition(-r[elig, k], L - 1)[:L]]
        sc = np.maximum(r[short, k], 1e-300)
        choice = rng.choice(short, size=len(rq), p=sc / sc.sum())
        fr = self._pool(elig)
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


def xs(x):
    return "inf" if x == INF else str(int(x))


def fname(job):
    kind, seed, pol, eps, X, var = job
    return os.path.join(OUT, "runs", f"{kind}_{seed}_{pol}_{eps:g}_X{xs(X)}_{var}.json")


def run(job):
    kind, seed, pol, eps, X, var = job
    fn = fname(job)
    if os.path.exists(fn):
        return fn, 0.0
    t0 = time.time()
    Wd = qx.forest_world(seed, qx.lam()) if kind == "forest" else qx.playground_world(seed)
    Wd = dict(Wd); Wd["Q"] = qs.S_SCALE * np.asarray(Wd["Q"], float)
    s = FreshSim(Wd, "standing", qs.CAP[kind], X, rule="b", w=0.5, seed=seed, n_new=10, n_att=0, p_det=0.0, tau=3)
    k = int(np.random.default_rng(800 + seed).integers(K)); s.k_new = k
    for t in range(T0):
        s.step()
    el = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    bv = s.Q[el] * s.skill[el, k]
    b_max = float(bv.max()); q_new = min(qs.Q_CAP, b_max + 0.05); s.q_new = q_new
    new = s.add_newcomers(10, k, Q=q_new, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True
    s.standing()
    s.policy = pol; s.eps_res = eps; s.variant = var; s.live = True
    best = []; ntop = 0
    for t in range(H):
        s.step()
        rk, _ = s.rank_in(new, k)
        best.append(int(rk.min())); ntop = int((rk <= 20).sum())
    best = np.array(best); hit = best <= 20
    Lg = np.array(s.log); PL = np.array(s.pool_log) if s.pool_log else np.zeros((0, 2))
    S = s.S_obs[new, k]; F = s.F_obs[new, k]
    out = dict(kind=kind, seed=seed, policy=pol, eps=eps, X=xs(X), variant=var, k=k, horizon=H, b_max=b_max, q_new=q_new,
               n_elig_incumbents=int(len(el)),
               ttt_top20=(int(np.argmax(hit)) + 1 if hit.any() else None), best_rank_end=int(best[-1]),
               n_new_top20_end=ntop, best_rank=best.tolist(),
               n_sel=int(Lg[:, 0].sum()), regret=float(Lg[:, 1].sum()), p_sum=float(Lg[:, 2].sum()),
               vstar=float(Lg[:, 3].sum()), nc_attr=float(Lg[:, 4].sum()), nc_sel=int(Lg[:, 5].sum()), n_k=int(Lg[:, 6].sum()),
               nc_sel_round=Lg[:, 5].astype(int).tolist(),
               new_obs_total=float((S + F).sum()), new_hist_min=int(s.hist[new].min()), new_hist_max=int(s.hist[new].max()),
               pool_size_mean=(float(PL[:, 0].mean()) if len(PL) else None),
               pool_size_end=(int(PL[-1, 0]) if len(PL) else None),
               pool_new_mean=(float(PL[:, 1].mean()) if len(PL) else None),
               pool_new_end=(int(PL[-1, 1]) if len(PL) else None),
               pool_new_round=(PL[:, 1].astype(int).tolist() if len(PL) else None),
               seconds=round(time.time() - t0, 1))
    tmp = fn + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, fn)
    return fn, time.time() - t0


def run_guard(a):
    """Skip the job if the file out/STOP exists (a clean way to end a run: touch out/STOP)."""
    job, stop = a
    if os.path.exists(stop):
        return None, 0.0
    return run(job)


def tiers():
    """Priority order. Each tier is a list of jobs (kind, seed, policy, eps, X, variant)."""
    def J(kind, seeds, cfgs):
        return [(kind, sd) + c for sd in seeds for c in cfgs]
    core = [("standing", 0.0, INF, "-"), ("reserve", 0.1, 5, "-"), ("reserve", 0.2, 5, "-"),
            ("reserve", 0.1, INF, "-"), ("reserve", 0.2, INF, "-"), ("thompson", 0.0, 5, "-"), ("thompson", 0.0, INF, "-")]
    perf = [("perf", 0.1, 5, "all"), ("perf", 0.2, 5, "all")]
    extra = [("reserve", e, X, "-") for e in (0.3, 0.05) for X in (5, INF)]
    x20 = [("reserve", 0.1, 20, "-"), ("reserve", 0.2, 20, "-"), ("thompson", 0.0, 20, "-"),
           ("perf", 0.1, 20, "all"), ("perf", 0.2, 20, "all")]
    x20e = [("reserve", 0.3, 20, "-"), ("reserve", 0.05, 20, "-")]
    perfl = [("perf", 0.2, 5, "logged"), ("perf", 0.1, 5, "logged")]
    PL2, PL1, PA2, PA1 = ("perf", 0.2, 5, "logged"), ("perf", 0.1, 5, "logged"), ("perf", 0.2, 5, "all"), ("perf", 0.1, 5, "all")
    ST, R25, R2I = ("standing", 0.0, INF, "-"), ("reserve", 0.2, 5, "-"), ("reserve", 0.2, INF, "-")
    key5 = [ST, R2I, PL2, PA2, R25]
    rest = [("reserve", 0.1, 5, "-"), ("reserve", 0.1, INF, "-"), PL1, PA1, ("thompson", 0.0, 5, "-"), ("thompson", 0.0, INF, "-")]
    old6 = [c for c in core if c != R25]                  # configurations a3 / q3_strict already ran on seeds 0 to 9
    e3 = [("reserve", 0.3, 5, "-")]
    return {
        1: J("forest", range(3), core + perf),            # full overlap with a3 and q3_strict: the reproduction check
        2: J("forest", range(3, 10), [R25, PA2, PL2]) + J("forest", range(3), [PL2]),   # seeds 0 to 9: what was never run
        3: J("playground", range(20), core + perf + [PL2, PL1]),
        4: J("forest", range(10, 20), key5),
        5: J("forest", range(10), [PL1]) + J("forest", range(3, 10), [PA1]),
        6: J("forest", range(20, 50), key5),
        7: J("forest", range(10, 20), rest),
        8: J("forest", range(10), e3),
        9: J("forest", range(3, 10), old6),               # completes the run-by-run check on seeds 3 to 9
        10: J("playground", range(20), extra) + J("forest", range(10, 20), e3) + J("forest", range(20), extra[1:]),
        11: J("forest", range(20, 50), rest),
        12: J("playground", range(20), x20 + x20e) + J("forest", range(20), x20 + x20e),
        13: J("playground", range(20, 50), core + perf + [PL2, PL1]),
    }


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    T = tiers()
    want = [int(x) for x in os.environ.get("FW_TIERS", ",".join(str(i) for i in sorted(T))).split(",")]
    jobs = [j for t in want for j in T[t]]
    import datapaths
    jobs = [j for j in jobs if j[0] in datapaths.worlds()]      # REP_BENCH_WORLDS=playground: synthetic jobs only
    if os.environ.get("FW_SEEDS"):
        keep = set(int(x) for x in os.environ["FW_SEEDS"].split(","))
        jobs = [j for j in jobs if j[1] in keep]
    todo = [j for j in jobs if not os.path.exists(fname(j))]
    print("jobs", len(jobs), "to do", len(todo), flush=True)
    nproc = int(os.environ.get("NPROC", 4))
    stop = os.path.join(OUT, "STOP")
    with Pool(nproc) as p:
        for i, (fn, sec) in enumerate(p.imap(run_guard, [(j, stop) for j in todo], chunksize=1)):
            if fn:
                print(os.path.basename(fn), round(sec, 1), "s; elapsed", round(time.time() - t0, 1), f"{i + 1}/{len(todo)}", flush=True)
    with open(os.path.join(OUT, "runtime.jsonl"), "a") as f:
        f.write(json.dumps(dict(tiers=want, horizon=H, nproc=nproc, n_todo=len(todo), wall_seconds=round(time.time() - t0, 1))) + "\n")
    print("freshwindow done", round(time.time() - t0, 1), "s, nproc", nproc)
