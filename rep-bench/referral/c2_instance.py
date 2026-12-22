"""R4 task C: non-degenerate replacement for the Appendix C.2 simulated bandit on the real graph.

Graph, arms and eigenbasis are exactly those of bandits/exp2_bandits.py ('pooled'): the
sibling-pooled largest tree of the REP Web invite forest (one connected component, 3,280 nodes),
arms = the 2,845 pooled nodes with observed fee bucket, combinatorial Laplacian L of the whole tree,
eigenvectors of smallest eigenvalue. Only the reward means change. Two instances:

  graded   g_v = pay(fees) + onchain + social with pay = {none 0, lt_100 1, gte_100 2},
           onchain = {0: 0, 1: 0.5, 2+: 1}, social = {0: 0, 1: 0.1, 2+: 0.2} (the ABM seed masses,
           suppressed -> 0); pooled nodes take the mean over merged leaves. The mean reward is the
           Laplacian-regularized interpolation f = argmin sum_arms (f_v - g_v)^2 + GAMMA f'Lf, mapped
           affinely to mu in [0.1, 0.9]. Distinct means, unique best arm.
  rare     target = the RARE_N arms with the highest interpolated gte_100 rate (same interpolation
           on the indicator fees == gte_100); mu = MU_HI on the target, MU_LO elsewhere.

Reward ~ Bernoulli(mu); pseudo-regret against mu*. Learners: SpectralUCB and spectral TS with
k = 50 and 200 (copy of exp2_bandits.linear with lambda a parameter), LinUCB on the four structural
features, UCB1, Beta(1,1) Thompson sampling on independent arms, uniform random. Widths and lambda
for the linear learners are chosen on 3 held-out seeds at T = 2000 from a 3x3 grid (lambda x kappa),
rule: minimal mean regret, ties to the larger kappa then the larger lambda. Evaluation: 20 seeds,
one run of T = 10,000 per seed, regret read at 500, 2,000 and 10,000.

Aggregates only; never prints or writes ids.
Usage: python -I -B c2_instance.py [tune|eval|all] [--nproc 2]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
R3 = os.path.normpath(os.path.join(HERE, "..", "bandits"))
OUT = os.path.join(HERE, "out")
sys.path.insert(0, R3)
import common as C            # noqa: E402  (round3 loader, unchanged)
import exp2_bandits as E      # noqa: E402

GAMMA = 1.0
RARE_N = 10
MU_HI, MU_LO = 0.7, 0.3
DELTA = 0.05
LAMS = [0.1, 1.0, 10.0]
KAPPAS = [0.01, 0.1, 1.0]
TUNE_SEEDS = [1000, 1001, 1002]
SEEDS = list(range(20))
T_MAX = 10000
CHECK = [500, 2000, 10000]
LINEAR = ["SpectralUCB_k50", "SpectralTS_k50", "SpectralUCB_k200", "SpectralTS_k200", "LinUCB"]
ALGS = LINEAR + ["UCB1", "TS_indep", "Random"]

PAY = {"none": 0.0, "lt_100": 1.0, "gte_100": 2.0}
ONC = {"0": 0.0, "1": 0.5, "2+": 1.0}
SOC = {"0": 0.0, "1": 0.1, "2+": 0.2}


def _attr_loader(kind):
    orig = C.load
    def ld():
        n = pd.read_parquet(C.R + "nodes_user.parquet"); _, c, p, N = orig()
        f = n["fees"]
        if kind == "graded":
            v = f.map(PAY).astype(float).values + n["att_onchain"].map(ONC).fillna(0).values \
                + n["att_social"].map(SOC).fillna(0).values
        else:
            v = (f == "gte_100").astype(float).values
        v = np.array(v, float); v[(f == "suppressed").values] = np.nan
        return v, c, p, N
    return orig, ld


def build(kind):
    """Full eigenbasis env with raw pooled attribute in env['raw']."""
    orig, ld = _attr_loader(kind)
    C.load = ld
    try:
        env = E.build_env("pooled", None, kmax=100000)     # n_graph = 3,280 <= 6000: full eigh
    finally:
        C.load = orig
    env["raw"] = env["mu"].copy()
    return env


def interpolate(env):
    X, ev, g = env["X"], env["eig"], env["raw"]
    a = np.linalg.solve(X.T @ X + GAMMA * np.diag(ev), X.T @ g)
    return X @ a, a


def make_instances():
    eg = build("graded"); er = build("rare")
    fg, ag = interpolate(eg); fr, ar = interpolate(er)
    mu_g = 0.1 + 0.8 * (fg - fg.min()) / (fg.max() - fg.min())
    top = np.argsort(-fr, kind="stable")[:RARE_N]
    mu_r = np.full(len(fr), MU_LO); mu_r[top] = MU_HI
    base = {k: eg[k] for k in ("X", "eig", "feats", "deg", "is_sybil", "n_graph")}
    stats = {}
    def energy(a, k):
        a = a[1:]                       # drop the constant eigenvector (eigenvalue 0)
        return float((a[:k - 1] ** 2).sum() / (a ** 2).sum())
    # share of the variance of mu explained by the first k eigenvectors restricted to the arms (R^2)
    def mu_energy(mu, k):
        X = base["X"][:, :k]; y = mu - mu.mean()
        a = np.linalg.lstsq(X, y, rcond=None)[0]
        return float(1 - ((y - X @ a) ** 2).sum() / (y ** 2).sum())
    for name, mu, raw, a in (("graded", mu_g, eg["raw"], ag), ("rare", mu_r, er["raw"], ar)):
        s = np.sort(mu)[::-1]
        stats[name] = dict(n_graph_nodes=int(base["n_graph"]), n_arms=int(len(mu)),
                           mu_star=round(float(s[0]), 4), n_best_arms=int((mu >= s[0] - 1e-12).sum()),
                           gap_best_second_distinct=round(float(s[0] - s[s < s[0] - 1e-12][0]), 4),
                           gap_to_second_arm=round(float(s[0] - s[1]), 4),
                           n_arms_within_0p05_of_best=int((mu >= s[0] - 0.05).sum()),
                           mean_mu=round(float(mu.mean()), 4), n_distinct_means=int(len(np.unique(np.round(mu, 9)))),
                           raw_attr_n_arms_at_max=int((raw >= raw.max() - 1e-12).sum()),
                           raw_attr_n_distinct=int(len(np.unique(np.round(raw, 9)))),
                           interp_energy_eigvec_2_to_50=round(energy(a, 50), 4),
                           interp_energy_eigvec_2_to_200=round(energy(a, 200), 4),
                           mu_R2_first50=round(mu_energy(mu, 50), 4),
                           mu_R2_first200=round(mu_energy(mu, 200), 4),
                           corr_mu_degree=round(float(np.corrcoef(mu, base["deg"])[0, 1]), 4))
    ev = base["eig"]
    spec = dict(n_eig_zero_in_first50=int((ev[:50] < 1e-8).sum()), n_eig_zero_total=int((ev < 1e-8).sum()),
                eig2=round(float(ev[1]), 6), eig50=round(float(ev[49]), 6), eig200=round(float(ev[199]), 6),
                n_eig_eq_1=int((np.abs(ev - 1) < 1e-8).sum()))
    return base, {"graded": mu_g, "rare": mu_r}, stats, spec


# ---------------- learners ----------------
def eff_dim_trunc(eigs, T, lam):
    mu = np.sort(eigs) + lam; c = T / np.log1p(T / lam); i = np.arange(1, len(mu) + 1)
    return int(i[(i - 1) * mu <= c].max())


def linear(X, prior_diag, T, mu, rng, kappa, d, mode, lam):
    """Copy of exp2_bandits.linear with lambda as a parameter (prior precision diag = eig + lambda)."""
    n, k = X.shape; Vinv = np.diag(1.0 / prior_diag); b = np.zeros(k); theta = np.zeros(k)
    s = np.einsum("ij,j,ij->i", X, 1.0 / prior_diag, X); pulls = np.empty(T, int)
    for t in range(T):
        width = kappa * np.sqrt(d * np.log1p((t + 1) / lam) + 2 * np.log(1 / DELTA))
        if mode == "ucb":
            sc = X @ theta + width * np.sqrt(np.maximum(s, 0))
        else:
            try: Cc = np.linalg.cholesky(Vinv)
            except np.linalg.LinAlgError: Cc = np.linalg.cholesky(Vinv + 1e-10 * np.eye(k))
            sc = X @ (theta + width * (Cc @ rng.standard_normal(k)))
        sc = sc + 1e-9 * rng.random(n)
        a = int(np.argmax(sc)); pulls[t] = a; r = float(rng.random() < mu[a]); x = X[a]
        u = Vinv @ x; den = 1 + x @ u; Vinv -= np.outer(u, u) / den; Xu = X @ u; s -= Xu * Xu / den
        b += r * x; theta = Vinv @ b
    return pulls


def ts_indep(T, mu, rng):
    n = len(mu); a_ = np.ones(n); b_ = np.ones(n); pulls = np.empty(T, int)
    for t in range(T):
        j = int(np.argmax(rng.beta(a_, b_))); r = rng.random() < mu[j]
        a_[j] += r; b_[j] += 1 - r; pulls[t] = j
    return pulls


def run(base, mu, alg, T, seed, kappa=0.0, lam=1.0):
    rng = np.random.default_rng(seed * 7919 + 17)
    if alg.startswith(("SpectralUCB", "SpectralTS")):
        k = int(alg.split("_k")[1]); X = base["X"][:, :k]; ev = base["eig"][:k]
        d = min(k, eff_dim_trunc(ev, T, lam))
        p = linear(X, ev + lam, T, mu, rng, kappa, d, "ucb" if alg.startswith("SpectralUCB") else "ts", lam)
    elif alg == "LinUCB":
        F = base["feats"]; p = linear(F, np.full(F.shape[1], lam), T, mu, rng, kappa, F.shape[1], "ucb", lam)
    elif alg == "UCB1":
        p = E.ucb1(np.arange(len(mu)), T, mu, rng)
    elif alg == "TS_indep":
        p = ts_indep(T, mu, rng)
    else:
        p = rng.integers(0, len(mu), T)
    return p


_G = {}
def _init():
    if not _G:
        base, mus, _, _ = make_instances(); _G["base"] = base; _G["mus"] = mus


def tune_job(a):
    inst, alg, seed, lam, kp = a; _init()
    mu = _G["mus"][inst]; p = run(_G["base"], mu, alg, 2000, seed, kp, lam)
    return a, float(2000 * mu.max() - mu[p].sum())


def eval_job(a):
    inst, alg, seed, lam, kp = a; _init()
    mu = _G["mus"][inst]; p = run(_G["base"], mu, alg, T_MAX, seed, kp, lam)
    best = mu >= mu.max() - 1e-12; near = mu >= mu.max() - 0.05
    cm = np.cumsum(mu[p]); out = {}
    for T in CHECK:
        out[str(T)] = dict(regret=float(T * mu.max() - cm[T - 1]), frac_best=float(best[p[:T]].mean()),
                           frac_within_0p05=float(near[p[:T]].mean()), mean_mu_pulled=float(cm[T - 1] / T),
                           distinct_arms=int(len(np.unique(p[:T]))))
    return a, out


def summ(v):
    v = np.asarray(v, float); lo, hi = np.quantile(v, [.025, .975])
    return {"mean": round(float(v.mean()), 4), "q025": round(float(lo), 4), "q975": round(float(hi), 4)}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    nproc = int(sys.argv[sys.argv.index("--nproc") + 1]) if "--nproc" in sys.argv else 2
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    base, mus, stats, spec = make_instances()
    json.dump({"label": "REAL-DERIVED pooled largest tree, aggregates only", "instances": stats, "spectrum": spec,
               "settings": dict(GAMMA=GAMMA, RARE_N=RARE_N, MU_HI=MU_HI, MU_LO=MU_LO)},
              open(os.path.join(OUT, "c2_instances.json"), "w"), indent=1)
    print(json.dumps({"instances": stats, "spectrum": spec}, indent=1), flush=True)
    if mode in ("tune", "all"):
        jobs = [(i, a, s, l, k) for i in mus for a in LINEAR for s in TUNE_SEEDS for l in LAMS for k in KAPPAS]
        with Pool(nproc) as P: res = P.map(tune_job, jobs, chunksize=4)
        tab = {}
        for (i, a, s, l, k), r in res: tab.setdefault(i, {}).setdefault(a, {}).setdefault((l, k), []).append(r)
        tune = {}
        for i, d in tab.items():
            tune[i] = {}
            for a, dd in d.items():
                mr = {f"lam={l},kappa={k}": round(float(np.mean(v)), 1) for (l, k), v in dd.items()}
                bestv = min(round(float(np.mean(v)), 1) for v in dd.values())
                cands = [(k, l) for (l, k), v in dd.items() if round(float(np.mean(v)), 1) == bestv]
                k_, l_ = max(cands)
                tune[i][a] = {"mean_regret_T2000": mr, "chosen": {"lam": l_, "kappa": k_}}
        json.dump({"grid": {"lam": LAMS, "kappa": KAPPAS}, "T": 2000, "seeds": TUNE_SEEDS,
                   "rule": "minimal mean regret (0.1-rounded); ties: larger kappa, then larger lambda",
                   "tune": tune, "runtime_s": round(time.time() - t0, 1)},
                  open(os.path.join(OUT, "c2_tune.json"), "w"), indent=1)
        print("tune done", round(time.time() - t0), "s", flush=True)
    if mode in ("eval", "all"):
        tune = json.load(open(os.path.join(OUT, "c2_tune.json")))["tune"]
        def hp(i, a):
            if a in LINEAR:
                c = tune[i][a]["chosen"]; return c["lam"], c["kappa"]
            return 1.0, 0.0
        jobs = [(i, a, s, *hp(i, a)) for i in mus for a in ALGS for s in SEEDS]
        jobs.sort(key=lambda j: -("k200" in j[1]))          # long jobs first
        with Pool(nproc) as P: res = P.map(eval_job, jobs, chunksize=1)
        acc = {}
        for (i, a, s, l, k), r in res: acc.setdefault(i, {}).setdefault(a, []).append(r)
        results = {i: {a: {T: {m: summ([r[T][m] for r in rows]) for m in rows[0][T]} for T in rows[0]}
                       for a, rows in d.items()} for i, d in acc.items()}
        out = {"label": "REAL-DERIVED pooled largest tree, aggregates only", "instances": stats, "spectrum": spec,
               "hyper": {i: {a: dict(zip(("lam", "kappa"), hp(i, a))) for a in ALGS} for i in mus},
               "seeds": len(SEEDS), "T_max": T_MAX, "interval": "2.5% and 97.5% quantiles over seeds",
               "results": results, "runtime_s": round(time.time() - t0, 1), "nproc": nproc}
        json.dump(out, open(os.path.join(OUT, "c2_results.json"), "w"), indent=1)
        for i, d in results.items():
            for a, v in d.items():
                print(i, a, {T: (x["regret"]["mean"], x["frac_best"]["mean"]) for T, x in v.items()})
        print("eval done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
