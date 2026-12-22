"""Exp 2 controls on the pooled tree (no sybils), same algorithms, same kappa as exp2_pooled:
 (a) target = fees gte_100 (rarer payment; pooled rate = mean over pooled leaves);
 (b) degree-binned null: the paid rates mu permuted within the exp1 degree bins (fresh permutation per seed),
     so any advantage of the spectral learners that survives is NOT from graph smoothness of payment.
 (c) first-pull diagnostic: mu of the arm SpectralUCB pulls at t=1 (deterministic: max prior variance)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp2_bandits as E, common as C

def build(variant, seed):
    if variant == "gte100":
        orig = C.load
        def load100():
            n = pd.read_parquet(C.R + "nodes_user.parquet"); pay, c, p, N = orig()
            s = n["fees"]; v = np.array((s == "gte_100").astype(float).values); v[(s == "suppressed").values] = np.nan
            return v, c, p, N
        C.load = load100; env = E.build_env("pooled", None, 200); C.load = orig; return env
    env = E.build_env("pooled", None, 200)
    if variant == "degperm":
        rng = np.random.default_rng(5000 + seed); key = np.digitize(env["deg"], [2, 3, 4, 6, 11, 21, 51]); mu = env["mu"].copy()
        for k in np.unique(key):
            g = np.flatnonzero(key == k); mu[g] = env["mu"][rng.permutation(g)]
        env["mu"] = mu
    return env

_C = {}
def job(a):
    variant, alg, T, seed, kp = a; key = (variant, seed if variant == "degperm" else 0)
    if key not in _C: _C.clear(); _C[key] = build(variant, seed)
    return a, E.run_alg(_C[key], alg, T, seed, kp)

if __name__ == "__main__":
    t0 = time.time(); kappa = json.load(open("exp2_pooled.json"))["kappa"]
    jobs = [(v, a, T, s, kappa[a]) for v in ("gte100", "degperm") for s in E.SEEDS for a in E.ALGS_POOLED for T in E.HORIZONS]
    with Pool(6) as P: res = P.map(job, jobs, chunksize=24)
    acc = {}
    for (v, a, T, s, kp), r in res: acc.setdefault(v, {}).setdefault(a, {}).setdefault(str(T), []).append(r)
    env100 = build("gte100", 0); env = build("paid", 0)
    first = {}
    for nm, ev in (("paid", env), ("gte100", env100)):
        for k in (50, 200):
            X = ev["X"][:, :k]; s = np.einsum("ij,j,ij->i", X, 1 / (ev["eig"][:k] + E.LAM), X); a0 = int(np.argmax(s))
            first[f"{nm},k={k}"] = {"mu_first_arm": float(ev["mu"][a0]), "degree_first_arm": int(ev["deg"][a0]),
                                    "rank_of_prior_var_among_arms": 1}
    out = {"label": "REAL-DERIVED pooled tree controls", "kappa": kappa, "env_gte100": E.env_stats(env100),
           "degperm_bins": [2, 3, 4, 6, 11, 21, 51], "first_pull_SpectralUCB": first,
           "results": {v: {a: {T: E.summarize(x) for T, x in d.items()} for a, d in dd.items()} for v, dd in acc.items()},
           "runtime_s": round(time.time() - t0, 1)}
    json.dump(out, open("exp2_controls.json", "w"), indent=1)
    for v, dd in out["results"].items():
        for a, d in dd.items(): print(v, a, {T: (x["regret"]["mean"], x["frac_paying"]["mean"]) for T, x in d.items()})
