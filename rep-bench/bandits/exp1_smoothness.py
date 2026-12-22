"""Exp 1: Rayleigh smoothness f'Lf / f'f of payment on the largest tree and on its sibling-pooled
quotient, vs 500 permutations of f within degree bins (pooled: also within weight bins and degree x
weight bins). Missing payment handled two ways: 'observed_induced' = induced subgraph of observed
nodes (a forest; degrees recomputed in it) and 'impute0' = full tree with missing set to 0.
Lower ratio = smoother. p = P(null <= observed), one-sided, (count+1)/(B+1)."""
import sys, json, time, numpy as np, networkx as nx
sys.path.insert(0, ".")
from common import forest, giant, quotient, lap
t0 = time.time(); B = 500; rng = np.random.default_rng(1)
U, pay, nk, _ = forest(); G = giant(U); H, fpool, wpool = quotient(G, pay)
def dbin(d):  # degree bins
    return np.digitize(d, [2, 3, 4, 6, 11, 21, 51])
def wbin(w):
    return np.digitize(w, [2, 3, 5, 10, 30])
def run(Gx, fx, keys):
    nodes = list(Gx); L = lap(Gx, nodes); f = np.array([fx[v] for v in nodes], float)
    r = lambda v: float(v @ (L @ v) / (v @ v)); obs = r(f); deg = np.asarray(L.diagonal()).ravel()
    res = {"n": len(nodes), "edges": Gx.number_of_edges(), "mean_f": round(float(f.mean()), 4), "observed": round(obs, 4)}
    for kname, kf in keys.items():
        key = kf(nodes, deg); grp = [np.flatnonzero(key == k) for k in np.unique(key)]
        null = np.empty(B)
        for b in range(B):
            z = f.copy()
            for g in grp: z[g] = f[rng.permutation(g)]
            null[b] = r(z)
        res["null_" + kname] = {"bins": len(grp), "mean": round(float(null.mean()), 4),
            "q05": round(float(np.quantile(null, .05)), 4), "q95": round(float(np.quantile(null, .95)), 4),
            "p_one_sided_smoother": float(((null <= obs).sum() + 1) / (B + 1)),
            "z": round(float((obs - null.mean()) / null.std()), 2)}
    return res
deg_key = lambda nodes, deg: dbin(deg)
w_key = lambda nodes, deg: wbin(np.array([wpool[v] for v in nodes]))
dw_key = lambda nodes, deg: dbin(deg) * 10 + wbin(np.array([wpool[v] for v in nodes]))
out = {"label": "REAL-DERIVED REP Web largest invite tree, payment = fees in {lt_100,gte_100}; aggregates only",
       "permutations": B, "degree_bins_edges": [2, 3, 4, 6, 11, 21, 51], "weight_bins_edges": [2, 3, 5, 10, 30]}
fG = {v: pay[v] for v in G}
obsG = [v for v in G if np.isfinite(fG[v])]
out["largest_tree"] = {
  "observed_induced": run(G.subgraph(obsG).copy(), fG, {"degree": deg_key}),
  "impute0": run(G, {v: (0.0 if np.isnan(x) else x) for v, x in fG.items()}, {"degree": deg_key})}
obsH = [v for v in H if np.isfinite(fpool[v])]
keysH = {"degree": deg_key, "weight": w_key, "degree_x_weight": dw_key}
out["pooled_tree"] = {
  "observed_induced": run(H.subgraph(obsH).copy(), fpool, keysH),
  "impute0": run(H, {v: (0.0 if np.isnan(x) else x) for v, x in fpool.items()}, keysH)}
out["observed_induced_components"] = {"largest_tree": nx.number_connected_components(G.subgraph(obsG)),
                                      "pooled_tree": nx.number_connected_components(H.subgraph(obsH))}
out["runtime_s"] = round(time.time() - t0, 1)
json.dump(out, open("exp1_smoothness.json", "w"), indent=1); print(json.dumps(out, indent=1))
