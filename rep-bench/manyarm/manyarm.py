"""Spectral learners with a repaired basis, and subsample-then-explore baselines, in the newcomer design.
Behind the paper's table with label tab:spectralmanyarm.

Forest world = SIMULATION SEEDED BY REAL DATA (needs --data-dir). Synthetic world ("playground") = SYNTHETIC.

Design as core/q3_strict.py and freshwindow/: same worlds and seeds, success scale 0.9, ten equally good newcomers 0.05
above the best eligible incumbent entering one intent after 10 warm-up rounds, mass 1.2, capacity cap (forest 25,
synthetic 9), capacity-capped oracle as the regret reference, history scale psi = 1, newcomers stay fresh (X = inf),
200 rounds after entry. Shortlisted = a newcomer reaches standing rank 20.

Configurations (name: meaning)
  spec_{ucb,ts}_k{K}_{none,ind,shared}
      SpectralUCB / spectral Thompson sampling of q3_strict.py (lambda = 0.01, width 1) on the K smoothest
      eigenvectors of the normalised Laplacian of the agent graph at entry (sparse Lanczos), with
        none    the truncated basis only (K = 50 is the paper's row; K = 200 is the larger basis)
        ind     plus one indicator coordinate per newcomer (10 extra coordinates)
        shared  plus one coordinate shared by the ten newcomers
        fresh   plus one coordinate shared by every provider that is fresh at entry (fewer than 5 interactions,
                newcomers included): the same information the paper's Thompson sampling and UCB get through
                their optimistic prior, and no label for who arrived
      Extra coordinates have prior mean 0 and prior precision TAU = 1 (prior standard deviation 1 in reward units,
      rewards are in [0, 1]); the truncated basis keeps prior precision eigenvalue + lambda.
  sub_{ucb,ts}_s{S}_{unif,new}
      Subsample-then-explore. At entry, per intent, a subset of S eligible providers is drawn once and kept:
        unif    uniformly from the eligible providers of the intent (newcomers are in the population)
        new     the arrivals (the ten newcomers, in their intent) are always in the subset; the other S - 10 are
                uniform incumbents. In the other seven intents "new" equals "unif".
      The paper's UCB or Thompson sampling (same priors as Table tab:q3) runs on the subset only. Requests that
      overflow the subset's capacity are served by the standing rule among the other providers.
      sub_ts_s{S}_unif is "plain Thompson sampling restricted to a random subset".
  diag_k{K}   no policy run: Lanczos for K eigenpairs, feature norms of newcomers and incumbents, seconds.
  ref_{standing,thompson,ucb}
      The reference rows of the table: standing alone and the Thompson sampling and UCB of core/q3_strict.py on all
      arms, from the same entry state (psi = 1, X = inf). They repeat runs of core/q3_strict.py (group C of
      REPRODUCE.md) so that this directory needs no other output; spec_{ucb,ts}_k50_none repeats its spectral rows.

Subsets use their own random stream (7000 + seed): one permutation of the eligible providers per intent, so subsets
are nested in S and shared by UCB and Thompson sampling. All configurations of a (world, seed) start from one
deep-copied entry state. One JSON per run in out/runs/; finished runs are skipped (resumable). Aggregates only.

Run (from this directory):
      NPROC=3 python -I manyarm.py playground                 the synthetic half of the table (tiers 2, 12, 14, 20)
      NPROC=3 python -I manyarm.py forest --data-dir DIR      the forest half (tiers 1, 10, 11, 13, 15, 16, 21, 22)
      MA_TIERS=2 MA_HORIZON=10 MA_OUT=out_smoke MA_SEEDS=1 python -I manyarm.py playground      (smoke test)
      MA_TIERS=...: explicit tiers (see tiers()); MA_DEADLINE=<epoch seconds>: no new run starts after it.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, time, json, copy
import numpy as np
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM)
import q3_exposure as qx
import q3_strict as qs
from common import K

T0 = 10
H = int(os.environ.get("MA_HORIZON", 200))
OUT = os.path.join(HERE, os.environ.get("MA_OUT", "out"))
DEADLINE = float(os.environ.get("MA_DEADLINE", "inf"))
TAU = 1.0
INF = float("inf")


class ManySim(qs.StrictSim):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.subset = None          # dict intent -> array of provider indices (subsample policies)
        self.base = None            # learner run on the subset
        self.overflow = 0           # live selections served by the standing fallback
        self.sub_sel = 0

    # spectral policies with a basis of any width (q3_strict hard-codes KSPEC in the Thompson draw)
    def _select(self, k, rq, req, elig, r, rng, cap_left):
        pol = self.policy if self.live else "standing"
        if pol not in ("spectral_ucb", "spectral_ts"):
            return super()._select(k, rq, req, elig, r, rng, cap_left)
        d = self.U.shape[1]
        Vi = np.linalg.inv(self.V[k]); th = Vi @ self.b[k]
        X = self.U[elig]
        if pol == "spectral_ts":
            B = min(32, len(rq))
            Lc = np.linalg.cholesky(Vi + 1e-12 * np.eye(d))
            ths = th[:, None] + self.v_ts * Lc @ rng.standard_normal((d, B))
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

    def _select_capped(self, k, rq, req, elig, r, rng):
        if not (self.live and self.subset is not None):
            return super()._select_capped(k, rq, req, elig, r, rng)
        sub = self.subset[k]
        sub = sub[self.active[sub]]
        self.policy = self.base
        out = super()._select_capped(k, rq, req, sub, r, rng)
        pend = np.nonzero(out < 0)[0]
        if len(pend):
            insub = np.zeros(self.T, bool); insub[sub] = True
            rest = elig[~insub[elig]]
            self.policy = "standing"
            out[pend] = super()._select_capped(k, rq[pend], req, rest, r, rng)
            self.policy = self.base
        self.overflow += len(pend); self.sub_sel += len(rq) - len(pend)
        return out

    def augment(self, new, mode):
        n = self.U.shape[0]
        if mode == "ind":
            E = np.zeros((n, len(new))); E[new, np.arange(len(new))] = 1.0
        elif mode == "fresh":                 # one coordinate shared by every provider that is fresh at entry
            idx = np.nonzero(self.provider & self.active)[0]
            E = np.zeros((n, 1)); E[idx[self.fresh(idx)], 0] = 1.0
        else:
            E = np.zeros((n, 1)); E[new, 0] = 1.0
        self.U = np.hstack([self.U, E])
        self.lamL = np.r_[self.lamL, np.full(E.shape[1], TAU - self.lam_r)]
        self.ridge_init()


def cname(c):
    if c[0] == "ref":
        return f"ref_{c[1]}"
    if c[0] == "spec":
        return f"spec_{c[1]}_k{c[2]}_{c[3]}"
    if c[0] == "sub":
        return f"sub_{c[1]}_s{c[2]}_{c[3]}"
    return f"diag_k{c[1]}"


def fname(kind, seed, c):
    return os.path.join(OUT, "runs", f"{kind}_{seed}_{cname(c)}.json")


def run(job):
    kind, seed, cfgs = job
    cfgs = [c for c in cfgs if not os.path.exists(fname(kind, seed, c))]
    if not cfgs or time.time() > DEADLINE or os.path.exists(os.path.join(OUT, "STOP")):
        return 0
    t0 = time.time()
    Wd = qx.forest_world(seed, qx.lam()) if kind == "forest" else qx.playground_world(seed)
    Wd = dict(Wd); Wd["Q"] = qs.S_SCALE * np.asarray(Wd["Q"], float)
    s = ManySim(Wd, "standing", qs.CAP[kind], INF, rule="b", w=0.5, seed=seed, n_new=10, n_att=0, p_det=0.0, tau=3)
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
    el_all = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    n_fresh = int(s.fresh(el_all).sum())
    # subsets: one permutation per intent
    rs = np.random.default_rng(7000 + seed)
    perm = {}
    for kk in range(K):
        e = np.nonzero(s.provider & s.active & s.claims[:, kk])[0]
        perm[kk] = e[rs.permutation(len(e))]
    t_entry = time.time() - t0
    bases = {}
    done = 0
    for c in cfgs:
        if time.time() > DEADLINE or os.path.exists(os.path.join(OUT, "STOP")):
            break
        t1 = time.time()
        extra = dict(n_active=int(s.active.sum()), n_fresh_elig=n_fresh)
        if c[0] in ("spec", "diag"):
            kk_ = c[2] if c[0] == "spec" else c[1]
            if kk_ not in bases:
                ts = time.time(); qs.KSPEC = kk_
                tmp = copy.copy(s)
                try:
                    tmp.build_spectral(seed); conv = True
                except Exception as ex:                      # ArpackNoConvergence and the like
                    bases[kk_] = None; conv = False; err = repr(ex)[:200]
                if conv:
                    bases[kk_] = (tmp.U, tmp.lamL, round(time.time() - ts, 1))
            if bases[kk_] is None:
                extra.update(failed=err)
                U = None
            else:
                U, lamL, secs = bases[kk_]
                nn = np.linalg.norm(U[new], axis=1); ni = np.linalg.norm(U[el], axis=1)
                extra.update(basis_k=kk_, eig_seconds=secs, eig_max=float(lamL.max()),
                             newcomer_feature_norm_median=float(np.median(nn)),
                             incumbent_feature_norm_median=float(np.median(ni)),
                             top20_feature_norm_median=float(np.median(np.linalg.norm(U[top20], axis=1))))
            if c[0] == "diag" or U is None:
                out = dict(kind=kind, seed=seed, config=cname(c), k=k, **extra, seconds=round(time.time() - t1, 1))
                with open(fname(kind, seed, c), "w") as f:
                    json.dump(out, f)
                done += 1
                continue
        sv = copy.deepcopy(s)
        if c[0] == "spec":
            sv.U, sv.lamL = U.copy(), lamL.copy()
            sv.ridge_init()
            if c[3] != "none":
                sv.augment(new, c[3])
            sv.policy = "spectral_" + c[1]
            extra.update(tau=TAU, dim=int(sv.U.shape[1]))
        elif c[0] == "ref":
            sv.policy = c[1]
        else:
            _, learner, S, var = c
            sub = {}
            for kk in range(K):
                p = perm[kk]
                if var == "new" and kk == k:
                    inc = p[~sv.is_new[p]]
                    sub[kk] = np.r_[new, inc[:max(S - len(new), 0)]]
                else:
                    sub[kk] = p[:S]
            sv.subset = sub; sv.base = {"ucb": "ucb", "ts": "thompson"}[learner]; sv.policy = sv.base
            extra.update(n_new_in_subset=int(sv.is_new[sub[k]].sum()), subset_size=int(len(sub[k])),
                         n_fresh_in_subset=int(sv.fresh(sub[k]).sum()))
        sv.live = True
        best = []; ntop = 0
        for t in range(H):
            sv.step()
            rk, _ = sv.rank_in(new, k)
            best.append(int(rk.min())); ntop = int((rk <= 20).sum())
        best = np.array(best); hit = best <= 20
        Lg = np.array(sv.log)
        out = dict(kind=kind, seed=seed, config=cname(c), k=k, horizon=H, b_max=b_max, q_new=q_new,
                   n_elig_incumbents=int(len(el)), **extra,
                   ttt_top20=(int(np.argmax(hit)) + 1 if hit.any() else None), best_rank_end=int(best[-1]),
                   n_new_top20_end=ntop, best_rank=best.tolist(),
                   n_sel=int(Lg[:, 0].sum()), regret=float(Lg[:, 1].sum()), p_sum=float(Lg[:, 2].sum()),
                   vstar=float(Lg[:, 3].sum()), nc_attr=float(Lg[:, 4].sum()), nc_sel=int(Lg[:, 5].sum()),
                   n_k=int(Lg[:, 6].sum()), nc_sel_round=Lg[:, 5].astype(int).tolist(),
                   overflow=int(sv.overflow), sub_sel=int(sv.sub_sel),
                   seconds=round(t_entry + time.time() - t1, 1))
        fn = fname(kind, seed, c); tmpf = fn + ".tmp"
        with open(tmpf, "w") as f:
            json.dump(out, f)
        os.replace(tmpf, fn)
        done += 1
    return done


def tiers(seeds):
    S = lambda *c: ("spec",) + c
    B = lambda *c: ("sub",) + c
    t1 = [S("ts", 50, "ind"), S("ucb", 50, "ind"), B("ts", 50, "new"), B("ucb", 50, "new"), B("ts", 50, "unif")]
    t2 = [B("ts", 200, "new"), B("ucb", 200, "new"), B("ts", 20, "new"), B("ucb", 20, "new"), B("ucb", 50, "unif")]
    t3 = [S("ts", 50, "shared"), S("ucb", 50, "shared"), B("ts", 200, "unif"), B("ts", 20, "unif")]
    t4 = [S("ts", 200, "none"), S("ucb", 200, "none")]
    t7 = [B("ts", 50, "new"), B("ts", 200, "new"), S("ts", 50, "ind")]
    ref = [("ref", "standing"), ("ref", "thompson"), ("ref", "ucb"), S("ucb", 50, "none"), S("ts", 50, "none")]
    J = lambda kind, sds, cf: [(kind, sd, cf) for sd in sds]
    t2a = [B("ts", 200, "new"), B("ts", 20, "new"), B("ucb", 200, "new")]
    t2b = [B("ucb", 20, "new"), B("ucb", 50, "unif")]
    return {
        1: J("forest", seeds, t1),
        2: J("playground", seeds, t1),
        3: J("forest", seeds, t2a),
        4: J("playground", seeds, t2 + t3),
        5: J("forest", seeds, t2b),
        6: J("forest", seeds[:3], t4) + J("playground", seeds[:3], t4),
        7: J("forest", seeds, t3),
        8: J("forest", range(10, 20), t7),
        9: [("forest", 0, [("diag", 1000)]), ("playground", 0, [("diag", 1000)])],
        # second invocation (2026-11-11, after tiers 1 and 2): what fits in the remaining budget, in priority order
        10: J("forest", seeds, [B("ts", 200, "new"), B("ts", 20, "new")]),
        11: J("forest", seeds[:3], t4),
        12: J("playground", seeds, [B("ts", 200, "new"), B("ts", 20, "new")]),
        13: J("forest", seeds[:3], [S("ts", 50, "fresh"), S("ucb", 50, "fresh")]),
        15: J("forest", seeds, [B("ts", 200, "unif")]),
        16: J("forest", range(10, 20), [B("ts", 200, "new")]),
        14: J("playground", seeds, [B("ucb", 50, "unif"), S("ts", 50, "fresh"), S("ucb", 50, "fresh")]),
        # reference rows (added for the package: the table then needs no output of another directory)
        20: J("playground", seeds, ref),
        21: J("forest", seeds, ref),
        22: J("forest", range(10, 20), [("ref", "standing")]),
    }


# the tiers behind the table as printed (the other tiers were planned and not run, or run on fewer seeds)
PAPER_TIERS = {"playground": [2, 12, 14, 20], "forest": [1, 10, 11, 13, 15, 16, 21, 22]}


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    seeds = list(range(int(os.environ.get("MA_SEEDS", 10))))
    T = tiers(seeds)
    kind = sys.argv[1] if len(sys.argv) > 1 else "playground"
    if kind not in PAPER_TIERS:
        sys.exit("usage: python -I manyarm.py playground|forest [--data-dir DIR]")
    order = [int(x) for x in os.environ["MA_TIERS"].split(",")] if os.environ.get("MA_TIERS") else PAPER_TIERS[kind]
    nproc = int(os.environ.get("NPROC", 3))
    n = 0
    with Pool(nproc) as p:
        for ti in order:
            tt = time.time()
            n_t = sum(p.imap_unordered(run, T[ti], chunksize=1))
            n += n_t
            print(f"tier {ti}: {n_t} runs, {time.time() - tt:.0f} s", flush=True)
    with open(os.path.join(OUT, "runtime.jsonl"), "a") as f:
        f.write(json.dumps(dict(tiers=order, horizon=H, nproc=nproc, n_runs=n, wall_seconds=round(time.time() - t0, 1))) + "\n")
    print("done", n, "runs", round(time.time() - t0, 1), "s")
