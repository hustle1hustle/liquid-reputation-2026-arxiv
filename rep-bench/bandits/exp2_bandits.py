"""Exp 2: bandit replay on the sibling-pooled largest tree (and the full largest tree), with sybil
injection on the pooled tree. Arms = nodes with observed payment; reward ~ Bernoulli(mu_i), mu_i = (pooled)
payment rate. Pseudo-regret vs best arm (mu* = max mu). Eigenbasis from the Laplacian of the WHOLE tree
(missing-payment nodes included as graph nodes, dropped as arms: their rows are removed from X).
Usage: python exp2_bandits.py tune|pooled|large|sybil   (each writes its own JSON)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np, networkx as nx, scipy.sparse.linalg as sla
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import forest, giant, quotient, tree_features, lap

LAM, DELTA, R_SUB = 1.0, 0.05, 0.5
SEEDS = list(range(20)); TUNE_SEEDS = [1000, 1001, 1002]; HORIZONS = [500, 2000, 10000]
KAPPA_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]; M_DEG = 100

def eff_dim_trunc(eigs, T, lam=LAM):
    mu = np.sort(eigs) + lam; c = T / np.log1p(T / lam); i = np.arange(1, len(mu) + 1)
    return int(i[(i - 1) * mu <= c].max())

# ---------------- environments ----------------
def build_env(kind, sybil=None, kmax=200):
    """kind: 'pooled' or 'large'. sybil: (m, g, seed) or None. Returns dict with X_spec (n_arm x kmax),
    eig (kmax), feats (n_arm x 5 incl intercept), mu (n_arm), degree (n_arm), is_sybil."""
    U, pay, nk, kids = forest(); G = giant(U)
    root = [v for v in G if v not in kids][0]
    if kind == "pooled":
        T_, f, w = quotient(G, pay)
    else:
        T_, f, w = G, {v: pay[v] for v in G}, {v: 1 for v in G}
    T_ = nx.Graph(T_); f = dict(f); w = dict(w); syb = set()
    nk = list(nk)
    if sybil is not None:
        m, g, s = sybil; rng = np.random.default_rng(10_000 + s)
        honest = sorted(T_.nodes); hubs_h = rng.choice(honest, g, replace=False); nid = max(honest) + 1
        heads = []
        for h in hubs_h:
            T_.add_edge(nid, h); heads.append(nid); syb.add(nid); f[nid] = 0.0; w[nid] = 1; nk.append(0); nid += 1
        for j in range(m - g):
            hd = heads[j % g]; T_.add_edge(nid, hd); syb.add(nid); f[nid] = 0.0; w[nid] = 1; nk.append(0); nk[hd] += 1; nid += 1
    nk = np.array(nk)
    nodes = list(T_.nodes); L = lap(T_, nodes)
    if len(nodes) <= 6000:
        ev, V = np.linalg.eigh(L.toarray()); ev, V = ev[:kmax], V[:, :kmax]
    else:
        ev, V = sla.eigsh(L, k=kmax, sigma=-1e-3, which="LM"); o = np.argsort(ev); ev, V = ev[o], V[:, o]
    ev = np.clip(ev, 0, None)
    depth, sub, fan = tree_features(T_, root, nk, w)
    arm = [i for i, v in enumerate(nodes) if np.isfinite(f[v])]
    an = [nodes[i] for i in arm]
    deg = np.array([T_.degree(v) for v in an], float)
    F = np.column_stack([deg, [depth[v] for v in an], [sub[v] for v in an], np.log1p([fan[v] for v in an])]).astype(float)
    F = (F - F.mean(0)) / F.std(0); F = np.column_stack([np.ones(len(an)), F])
    return {"X": V[arm], "eig": ev, "feats": F, "mu": np.array([f[v] for v in an]), "deg": deg,
            "is_sybil": np.array([v in syb for v in an]), "n_graph": len(nodes)}

# ---------------- algorithms ----------------
def linear(X, prior_diag, T, mu, rng, kappa, d, mode):
    n, k = X.shape; Vinv = np.diag(1.0 / prior_diag); b = np.zeros(k); theta = np.zeros(k)
    s = np.einsum("ij,j,ij->i", X, 1.0 / prior_diag, X); pulls = np.empty(T, int)
    for t in range(T):
        width = kappa * np.sqrt(d * np.log1p((t + 1) / LAM) + 2 * np.log(1 / DELTA))
        if mode == "ucb":
            sc = X @ theta + width * np.sqrt(np.maximum(s, 0))
        else:  # Thompson (Kocak et al. 2014): theta ~ N(theta_hat, v^2 V^-1)
            try: C = np.linalg.cholesky(Vinv)
            except np.linalg.LinAlgError: C = np.linalg.cholesky(Vinv + 1e-10 * np.eye(k))
            sc = X @ (theta + width * (C @ rng.standard_normal(k)))
        sc = sc + 1e-9 * rng.random(n)
        a = int(np.argmax(sc)); pulls[t] = a; r = float(rng.random() < mu[a]); x = X[a]
        u = Vinv @ x; den = 1 + x @ u; Vinv -= np.outer(u, u) / den; Xu = X @ u; s -= Xu * Xu / den
        b += r * x; theta = Vinv @ b
    return pulls

def ucb1(arms, T, mu, rng):
    n = len(arms); cnt = np.zeros(n); sm = np.zeros(n); pulls = np.empty(T, int); order = rng.permutation(n)
    for t in range(T):
        if t < n: j = order[t]
        else: j = int(np.argmax(sm / cnt + np.sqrt(2 * np.log(t + 1) / cnt) + 1e-9 * rng.random(n)))
        a = arms[j]; r = float(rng.random() < mu[a]); cnt[j] += 1; sm[j] += r; pulls[t] = a
    return pulls

def run_alg(env, alg, T, seed, kappa):
    rng = np.random.default_rng(seed * 7919 + T); mu = env["mu"]
    if alg.startswith(("SpectralUCB", "SpectralTS")):
        k = int(alg.split("_k")[1]); X = env["X"][:, :k]; ev = env["eig"][:k]
        d = min(k, eff_dim_trunc(ev, T))
        p = linear(X, ev + LAM, T, mu, rng, kappa, d, "ucb" if alg.startswith("SpectralUCB") else "ts")
    elif alg == "LinUCB":
        F = env["feats"]; p = linear(F, np.full(F.shape[1], LAM), T, mu, rng, kappa, F.shape[1], "ucb")
    elif alg == "UCB1":
        p = ucb1(np.arange(len(mu)), T, mu, rng)
    elif alg == "degreeUCB":
        p = ucb1(np.argsort(-env["deg"], kind="stable")[:M_DEG], T, mu, rng)
    elif alg == "Random":
        p = rng.integers(0, len(mu), T)
    mp = mu[p]
    return {"regret": float(T * mu.max() - mp.sum()), "frac_paying": float((mp > 0).mean()),
            "mean_mu_pulled": float(mp.mean()), "frac_sybil": float(env["is_sybil"][p].mean()),
            "distinct_arms": int(len(np.unique(p)))}

def summarize(rows):
    out = {}
    for key in rows[0]:
        v = np.array([r[key] for r in rows], float)
        lo, hi = np.quantile(v, [.025, .975])
        out[key] = {"mean": round(float(v.mean()), 4), "ci95_lo": round(float(lo), 4), "ci95_hi": round(float(hi), 4)}
    return out

ALGS_POOLED = ["SpectralUCB_k50", "SpectralUCB_k200", "SpectralTS_k50", "SpectralTS_k200", "LinUCB", "UCB1", "degreeUCB", "Random"]
TUNED = ["SpectralUCB_k50", "SpectralUCB_k200", "SpectralTS_k50", "SpectralTS_k200", "LinUCB"]
_ENV = {}
def _job(args):
    envkey, alg, T, seed, kappa = args
    if envkey not in _ENV:
        _ENV.clear(); kind, syb, kmax = envkey; _ENV[envkey] = build_env(kind, syb, kmax)
    return args, run_alg(_ENV[envkey], alg, T, seed, kappa)

def pool_map(jobs, procs=10):
    # group by env so each worker builds an env once per chunk
    jobs = sorted(jobs, key=lambda j: (str(j[0]), j[1]))
    with Pool(procs) as P: return P.map(_job, jobs, chunksize=max(1, len(jobs) // (procs * 4)))

def env_stats(env):
    mu = env["mu"]
    return {"n_graph_nodes": env["n_graph"], "n_arms": int(len(mu)), "mu_star": float(mu.max()),
            "n_arms_mu_eq_max": int((mu == mu.max()).sum()), "share_arms_paying": round(float((mu > 0).mean()), 4),
            "mean_mu": round(float(mu.mean()), 4), "n_sybil_arms": int(env["is_sybil"].sum())}

if __name__ == "__main__":
    mode = sys.argv[1]; t0 = time.time()
    if mode == "tune":
        out = {}
        for kind in ("pooled", "large"):
            ek = (kind, None, 200); jobs = [(ek, a, 2000, s, kp) for a in TUNED for s in TUNE_SEEDS for kp in KAPPA_GRID]
            if kind == "large": jobs = [j for j in jobs if j[1] in ("SpectralUCB_k200", "SpectralTS_k200", "LinUCB")]
            res = pool_map(jobs); tab = {}
            for (ek_, a, T, s, kp), r in res: tab.setdefault(a, {}).setdefault(str(kp), []).append(r["regret"])
            out[kind] = {}
            for a, d in tab.items():
                mr = {kp: round(float(np.mean(v)), 1) for kp, v in d.items()}; best = min(mr.values())
                # tie-break: LARGEST kappa among those with the minimal (0.1-rounded) mean regret
                out[kind][a] = {"mean_regret_by_kappa": mr, "best_kappa": max(float(kp) for kp, v in mr.items() if v == best)}
        out.update({"T": 2000, "seeds": TUNE_SEEDS, "grid": KAPPA_GRID, "runtime_s": round(time.time() - t0, 1),
                    "tie_break": "largest kappa among minimal 0.1-rounded mean regret", "width": "kappa*sqrt(d*log(1+t/lam)+2log(1/delta)), lam=1, delta=0.05, d=min(k, truncated eff. dim at T); TS uses it as posterior scale v"})
        json.dump(out, open("exp2_tune.json", "w"), indent=1); print(json.dumps(out, indent=1)); sys.exit()
    tune = json.load(open("exp2_tune.json"))
    def kap(kind, a):
        src = tune.get(kind, {}).get(a) or tune["pooled"].get(a)
        return src["best_kappa"] if src else 0.0
    if mode in ("pooled", "large"):
        kmax = 200 if mode == "pooled" else int(sys.argv[2]) if len(sys.argv) > 2 else 200
        algs = ALGS_POOLED if mode == "pooled" else [f"SpectralUCB_k{kmax}", f"SpectralTS_k{kmax}", "LinUCB", "UCB1", "degreeUCB", "Random"]
        ek = (mode, None, kmax); kp = lambda a: kap(mode, a.replace(f"_k{kmax}", "_k200")) if mode == "large" else kap(mode, a)
        jobs = [(ek, a, T, s, kp(a)) for a in algs for T in HORIZONS for s in SEEDS]
        res = pool_map(jobs); acc = {}
        for (e_, a, T, s, k_), r in res: acc.setdefault(a, {}).setdefault(str(T), []).append(r)
        env = build_env(mode, None, kmax)
        out = {"label": "REAL-DERIVED REP Web largest tree, aggregates only", "env": env_stats(env), "seeds": len(SEEDS),
               "kappa": {a: kp(a) for a in algs}, "d_used": {f"k{k},T{T}": min(k, eff_dim_trunc(env["eig"][:k], T)) for k in ((50, 200) if mode == "pooled" else (kmax,)) for T in HORIZONS},
               "results": {a: {T: summarize(v) for T, v in d.items()} for a, d in acc.items()}, "runtime_s": round(time.time() - t0, 1)}
        json.dump(out, open(f"exp2_{mode}{'' if mode == 'pooled' else '_k' + str(kmax)}.json", "w"), indent=1)
        print(json.dumps({a: {T: (v["regret"]["mean"], v["frac_paying"]["mean"]) for T, v in d.items()} for a, d in out["results"].items()}, indent=0))
    if mode == "sybil":
        out = {"label": "REAL-DERIVED pooled tree + SYNTHETIC sybil leaves (reward 0)", "seeds": len(SEEDS), "configs": {},
               "construction": "g sybil heads each joined by one attack edge to a distinct uniformly random honest pooled node; remaining m-g sybils attached round-robin as leaves of the heads (g stars). Placement redrawn per seed. Sybils are not re-pooled. Laplacian eigenbasis recomputed on the augmented tree."}
        jobs = []
        for m in (100, 1000):
            for g in (1, 10, 100):
                for s in SEEDS:
                    for a in ALGS_POOLED:
                        for T in HORIZONS: jobs.append((("pooled", (m, g, s), 200), a, T, s, kap("pooled", a)))
        res = pool_map(jobs); acc = {}
        for ((kind, (m, g, s), _), a, T, s_, k_), r in res: acc.setdefault(f"m={m},g={g}", {}).setdefault(a, {}).setdefault(str(T), []).append(r)
        for c, d in acc.items(): out["configs"][c] = {a: {T: summarize(v) for T, v in dd.items()} for a, dd in d.items()}
        out["runtime_s"] = round(time.time() - t0, 1)
        json.dump(out, open("exp2_sybil.json", "w"), indent=1); print("done", out["runtime_s"])
