"""Part 1 (REAL DATA): smoothness per signal on the REP Web invite forest.
Rayleigh ratio y'Ly / y'y of the CENTRED signal against 500 permutations within degree bins (same bins as
bandits/exp1_smoothness.py), plus an unrestricted permutation null, on the largest tree and its
sibling-pooled quotient, observed-induced and imputed (missing -> mean, i.e. 0 after centring; exp1 used 0
before centring, reproduced separately for payment). Temporal outcomes (invites after T, number of
invitees after T, new attestation after T) are evaluated on the graph as of T (edges with invite_week <= T),
so the outcome's own edges are not in the graph. Low-frequency energy share: share of the centred signal's
energy in the 50 (and 200) eigenvectors of smallest eigenvalue of the pooled tree's Laplacian.
Run: OMP_NUM_THREADS=3 python -I part1_smoothness.py"""
import sys, json, time, numpy as np, pandas as pd, networkx as nx
sys.path.insert(0, ".")
from a4common import *
t0 = time.time(); B = 500
DE = [2, 3, 4, 6, 11, 21, 51]
dbin = lambda d: np.digitize(d, DE)
n, SIG = node_signals(); c, p, wk, idx = edges_idx(n); N = len(n)

def rayleigh_test(Gx, f, rng, rng_u, centre=True, unbinned=True):
    nodes = list(Gx); L = lap(Gx, nodes); y = np.array([f[v] for v in nodes], float)
    mean = float(y.mean())
    if centre: y = y - mean
    yy = float(y @ y)
    if yy <= 0: return None
    r = lambda v: float(v @ (L @ v) / yy); obs = r(y); deg = np.asarray(L.diagonal()).ravel()
    key = dbin(deg); grp = [np.flatnonzero(key == k) for k in np.unique(key)]
    null = np.empty(B)
    for b in range(B):
        z = y.copy()
        for g in grp: z[g] = y[rng.permutation(g)]
        null[b] = r(z)
    res = {"n": len(nodes), "edges": Gx.number_of_edges(), "mean": round(mean, 4), "rayleigh": round(obs, 4),
           "null_degree": {"bins": len(grp), "mean": round(float(null.mean()), 4), "sd": round(float(null.std()), 5),
                           "q05": round(float(np.quantile(null, .05)), 4), "q95": round(float(np.quantile(null, .95)), 4),
                           "z": round(float((obs - null.mean()) / null.std()), 2),
                           "p_one_sided_smoother": float(((null <= obs).sum() + 1) / (B + 1)),
                           "p_one_sided_rougher": float(((null >= obs).sum() + 1) / (B + 1))}}
    if unbinned:
        nu = np.array([r(y[rng_u.permutation(len(y))]) for _ in range(B)])
        res["null_unbinned"] = {"mean": round(float(nu.mean()), 4), "sd": round(float(nu.std()), 5),
                                "z": round(float((obs - nu.mean()) / nu.std()), 2),
                                "p_one_sided_smoother": float(((nu <= obs).sum() + 1) / (B + 1)),
                                "p_one_sided_rougher": float(((nu >= obs).sum() + 1) / (B + 1))}
    return res

def lowfreq(Hx, f, rng, ks=(50, 200)):
    """Energy share of the centred signal (missing -> 0 after centring) in the k lowest eigenvectors; null =
    permutation of the observed values within degree bins of the full pooled tree."""
    nodes = list(Hx); L = lap(Hx, nodes).toarray(); w, U = np.linalg.eigh(L)
    y = np.array([f[v] for v in nodes], float); ob = np.isfinite(y)
    yc = np.where(ob, y - np.nanmean(y), 0.0); yy = float(yc @ yc)
    if yy <= 0: return None
    deg = np.diag(L); key = dbin(deg[ob]); oi = np.flatnonzero(ob)
    grp = [oi[np.flatnonzero(key == k)] for k in np.unique(key)]
    Z = np.tile(yc, (B, 1))
    for b in range(B):
        for g in grp: Z[b, g] = yc[rng.permutation(g)]
    out = {"n_nodes": len(nodes), "n_observed": int(ob.sum()), "lambda_2": float(w[1]), "lambda_50": float(w[49]), "lambda_200": float(w[199])}
    for k in ks:
        Uk = U[:, :k]; sh = float(((Uk.T @ yc) ** 2).sum() / yy); nl = ((Z @ Uk) ** 2).sum(1) / yy
        out[f"k={k}"] = {"share": round(sh, 4), "null_mean": round(float(nl.mean()), 4), "null_q95": round(float(np.quantile(nl, .95)), 4),
                         "z": round(float((sh - nl.mean()) / nl.std()), 2), "white_noise_share": round((k - 1) / (len(nodes) - 1), 4)}
    return out

def four(G, H, grp, sig, rngs, pay_exact=False):
    """largest tree and pooled tree, observed-induced and imputed-to-mean."""
    rng, rng_u = rngs; out = {}
    fG = {v: sig[v] for v in G}; fH = pooled(sig, grp)
    obsG = [v for v in G if np.isfinite(fG[v])]; obsH = [v for v in H if np.isfinite(fH[v])]
    mG = np.mean([fG[v] for v in obsG]); mH = np.mean([fH[v] for v in obsH])
    out["largest_tree/observed_induced"] = rayleigh_test(G.subgraph(obsG).copy(), fG, rng, rng_u)
    if len(obsG) < G.number_of_nodes():
        out["largest_tree/impute_mean"] = rayleigh_test(G, {v: (mG if np.isnan(x) else x) for v, x in fG.items()}, rng, rng_u)
    out["pooled_tree/observed_induced"] = rayleigh_test(H.subgraph(obsH).copy(), fH, rng, rng_u)
    if len(obsH) < H.number_of_nodes():
        out["pooled_tree/impute_mean"] = rayleigh_test(H, {v: (mH if np.isnan(x) else x) for v, x in fH.items()}, rng, rng_u)
    out["pooled_tree/lowfreq"] = lowfreq(H, fH, rng_u)
    return out

out = {"label": "REAL DATA: pseudonymized REP Web invite forest; aggregates only", "permutations": B, "degree_bin_edges": DE,
       "definition": "rayleigh = y'Ly / y'y with y centred over the nodes of the evaluated graph; z = (obs - null mean) / null sd; negative z = smoother than the null",
       "signals": {}}
U, pay, nk, _ = forest(); G = giant(U); H0, fpool0, _ = quotient(G, pay); H, grp = quotient_groups(G)
assert set(H) == set(H0) and H.number_of_edges() == H0.number_of_edges()
pp = pooled(SIG["payment"], grp); assert all((np.isnan(pp[v]) and np.isnan(fpool0[v])) or abs(pp[v] - fpool0[v]) < 1e-12 for v in H)
out["graphs_final"] = {"largest_tree_nodes": G.number_of_nodes(), "pooled_tree_nodes": H.number_of_nodes()}

# (0) exact reproduction of exp1 for payment: uncentred, missing -> 0, rng(1) consumed in exp1's order
rng = np.random.default_rng(1); dummy = np.random.default_rng(0)
fG = {v: pay[v] for v in G}; obsG = [v for v in G if np.isfinite(fG[v])]; obsH = [v for v in H if np.isfinite(pp[v])]
rep = {"largest_tree/observed_induced": rayleigh_test(G.subgraph(obsG).copy(), fG, rng, dummy, centre=False, unbinned=False),
       "largest_tree/impute0": rayleigh_test(G, {v: (0.0 if np.isnan(x) else x) for v, x in fG.items()}, rng, dummy, centre=False, unbinned=False),
       "pooled_tree/observed_induced": rayleigh_test(H.subgraph(obsH).copy(), pp, rng, dummy, centre=False, unbinned=False)}
out["payment_exp1_reproduction_uncentred"] = rep
print("exp1 reproduction (pooled obs-induced):", rep["pooled_tree/observed_induced"]["rayleigh"], rep["pooled_tree/observed_induced"]["null_degree"])

# (1) static signals on the final graph
for i, (name, sig) in enumerate(SIG.items()):
    out["signals"][name] = {"graph": "final", **four(G, H, grp, sig, (np.random.default_rng([1, i]), np.random.default_rng([2, i])))}
    print(name, {k: (v["rayleigh"], v["null_degree"]["mean"], v["null_degree"]["z"]) for k, v in out["signals"][name].items() if "lowfreq" not in k and k != "graph"},
          out["signals"][name]["pooled_tree/lowfreq"]["k=50"], flush=True)

# (2) temporal outcomes on the graph as of T
is_child = np.zeros(N, bool); is_child[c] = True
out["graphs_asof"] = {}
for j, T in enumerate(["2026-W38", "2026-W39", "2026-W40"]):
    pre = wk <= T; post = ~pre
    present = ~is_child; present[c[pre]] = True
    UT = nx.Graph(); UT.add_nodes_from(np.flatnonzero(present).tolist()); UT.add_edges_from(zip(p[pre].tolist(), c[pre].tolist()))
    GT = giant(UT); HT, grpT = quotient_groups(GT)
    out["graphs_asof"][T] = {"forest_nodes": UT.number_of_nodes(), "forest_edges": UT.number_of_edges(), "largest_tree_nodes": GT.number_of_nodes(),
                             "largest_tree_subset_of_final": bool(set(GT) <= set(G)), "pooled_tree_nodes": HT.number_of_nodes(), "edges_after_T": int(post.sum())}
    cnt = np.bincount(p[post], minlength=N).astype(float)
    lab = pd.read_parquet(AUX + f"labels_asof_{T}.parquet"); li = idx.reindex(lab.user_pid).values.astype(int)
    ya = np.full(N, np.nan); ya[li] = lab.y_new_award.values; yo = np.full(N, np.nan); yo[li] = lab.y_new_onchain_trading_award.values
    tsig = {f"invites_after_{T[-3:]}": (cnt > 0).astype(float), f"n_invitees_after_{T[-3:]}": cnt, f"log1p_n_invitees_after_{T[-3:]}": np.log1p(cnt),
            f"new_attestation_after_{T[-3:]}": ya, f"new_onchain_trading_attestation_after_{T[-3:]}": yo}
    for i, (name, sig) in enumerate(tsig.items()):
        res = four(GT, HT, grpT, sig, (np.random.default_rng([3, j, i]), np.random.default_rng([4, j, i])))
        res["positives_in_largest_tree"] = int(np.nansum([sig[v] > 0 for v in GT]))
        out["signals"][name] = {"graph": f"as of {T}", **res}
        print(name, res["positives_in_largest_tree"], {k: (v["n"], v["mean"], v["rayleigh"], v["null_degree"]["mean"], v["null_degree"]["z"], v["null_unbinned"]["z"]) for k, v in res.items() if isinstance(v, dict) and "null_degree" in v},
              res["pooled_tree/lowfreq"]["k=50"], flush=True)
    if T == "2026-W39":
        # (3) the previous run (effective_dimension.py): whole forest as of W39, uncentred 0/1 outcome,
        # 25 log-degree bins; here with 500 permutations and a z-score, uncentred and centred.
        order = list(UT.nodes); L = nx.laplacian_matrix(UT, nodelist=order).astype(float)
        y = (cnt[order] > 0).astype(float); deg = np.asarray(L.diagonal()).ravel()
        bins = np.digitize(np.log1p(deg), np.linspace(0, np.log1p(deg.max()) + 1e-9, 25)); groups = [np.flatnonzero(bins == b) for b in np.unique(bins)]
        rg = np.random.default_rng(0); chk = {"users": len(order), "positives": int(y.sum()), "log_degree_bins": len(groups)}
        for cname, v in (("uncentred", y), ("centred", y - y.mean())):
            r = lambda u: float(u @ (L @ u) / (v @ v)); obs = r(v)
            nb = np.empty(B); nu = np.empty(B)
            for b in range(B):
                z = v.copy()
                for g in groups: z[g] = v[rg.permutation(g)]
                nb[b] = r(z); nu[b] = r(v[rg.permutation(len(v))])
            chk[cname] = {"dirichlet_ratio": round(obs, 4), "degree_binned_null_mean": round(float(nb.mean()), 4), "degree_binned_null_sd": round(float(nb.std()), 4),
                          "degree_binned_z": round(float((obs - nb.mean()) / nb.std()), 2), "degree_binned_p_smoother": float(((nb <= obs).sum() + 1) / (B + 1)),
                          "unbinned_null_mean": round(float(nu.mean()), 4), "unbinned_z": round(float((obs - nu.mean()) / nu.std()), 2)}
        out["previous_run_check_whole_forest_W39"] = chk; print("previous-run check", chk, flush=True)
out["runtime_s"] = round(time.time() - t0, 1)
json.dump(out, open("results_part1_smoothness.json", "w"), indent=1); print("done", out["runtime_s"])
