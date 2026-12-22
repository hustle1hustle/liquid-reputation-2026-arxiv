"""Part 2 (REAL DATA reference + HYPOTHETICAL augmentations): what would make the effective dimension small.
d = max{i : (i-1) lambda_i <= B_T}, lambda_i eigenvalues of L + gamma I, B_T = T / log(1 + T/gamma) (Valko et al. 2014).
Reference graph: the sibling-pooled largest tree of the REP Web invite forest (3,280 nodes, REAL DATA).
Every other graph is HYPOTHETICAL: the real tree plus synthetic cross edges, a stochastic block model of the same
size, or a k-nearest-neighbour graph on the real attested-attribute vectors of the same nodes.
Run: OMP_NUM_THREADS=3 python -I part2_effdim.py   (resumes from results_part2_effdim.json if present; delete it for a full rerun)"""
import sys, json, time, numpy as np, networkx as nx, scipy.sparse as sp
sys.path.insert(0, ".")
from a4common import *
t0 = time.time(); SEEDS = [0, 1, 2, 3, 4]; TS = [1000, 10000, 100000]; GAMS = [0.01, 1.0]
n_df, SIG = node_signals(); U, pay, nk, child_set = forest(); G = giant(U); H, grp = quotient_groups(G)
nodes = list(H); n = len(nodes); pos = {v: i for i, v in enumerate(nodes)}
te = np.array([(pos[a], pos[b]) for a, b in H.edges()])

def Lap(edges, w=None):
    e = np.asarray(edges); w = np.ones(len(e)) if w is None else np.asarray(w, float)
    A = sp.coo_matrix((w, (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A = A + A.T
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).toarray(), A

def dedupe(e):
    e = np.asarray(e); e = e[e[:, 0] != e[:, 1]]; e = np.sort(e, 1); return np.unique(e, axis=0)

def effdim(mu, T, gam):
    B = T / np.log1p(T / gam); lam = mu + gam; i = np.arange(1, len(mu) + 1)
    return int(i[(i - 1) * lam <= B].max())

def stats(edges, w=None):
    L, A = Lap(edges, w); mu = np.clip(np.linalg.eigvalsh(L), 0, None); deg = np.asarray((A > 0).sum(1)).ravel(); wdeg = np.diag(L)
    out = {"edges": int(len(edges)), "mean_degree": round(float(deg.mean()), 2), "min_degree": int(deg.min()),
           "share_nodes_weighted_degree_below_10": round(float((wdeg < 10).mean()), 4), "zero_eigs": int((mu < 1e-8).sum()),
           "eigs_below_9.97": int((mu < 1e4 / np.log1p(1e4) / 99 - 1).sum()), "mu_100": round(float(mu[99]), 4)}
    for T in TS:
        for g in GAMS: out[f"d,T={T},gamma={g}"] = effdim(mu, T, g)
    return out

def agg(runs):
    out = {"seeds": len(runs)}
    for k in runs[0]:
        v = np.array([r[k] for r in runs], float); out[k] = {"mean": round(float(v.mean()), 2), "min": float(v.min()), "max": float(v.max())}
    return out

res = {"label": "pooled largest tree: REAL DATA. All augmented graphs, block models and kNN graphs: HYPOTHETICAL (synthetic edges on the real node set).",
       "definition": "d = max{i : (i-1)(mu_i + gamma) <= T/log(1+T/gamma)}, mu_i Laplacian eigenvalues; d < 100 at T=1e4, gamma=1 iff mu_100 > 9.97, i.e. fewer than 100 Laplacian eigenvalues below 9.97",
       "n": n, "sqrt_T": {str(T): round(T ** .5, 1) for T in TS}, "seeds": SEEDS, "graphs": {}}
import os
if os.path.exists("results_part2_effdim.json"):  # resume support: keep finished graph families
    res["graphs"] = json.load(open("results_part2_effdim.json"))["graphs"]
ref = stats(te); res["graphs"]["pooled_tree (REAL)"] = ref; print("reference", ref, flush=True)
assert ref["d,T=10000,gamma=1.0"] == 786 and ref["d,T=10000,gamma=0.01"] == 1188

# rooted structure: root = the node of the largest tree that is nobody's invitee
root = [v for v in G if v not in child_set]; assert len(root) == 1; root = root[0]
if root not in H: root = max(H, key=H.degree)
par = {root: None}
for a, b in nx.bfs_edges(H, root): par[b] = a
lin = np.zeros(n, int)
for v in nodes:
    u = v
    while par[u] is not None and par[u] != root: u = par[u]
    lin[pos[v]] = pos[u]
_, lin = np.unique(lin, return_inverse=True); lsz = np.bincount(lin)
kids = {}
for v, q in par.items():
    if q is not None: kids.setdefault(q, []).append(pos[v])
sib_sizes = np.array([len(k) for k in kids.values()])
res["tree_structure"] = {"depth1_lineages": int(len(lsz)), "largest_lineage_share": round(float(lsz.max() / n), 4),
                         "lineages_with_2plus_nodes": int((lsz > 1).sum()), "parents": int(len(kids)), "max_children": int(sib_sizes.max()),
                         "sibling_pairs_total": int((sib_sizes * (sib_sizes - 1) // 2).sum()), "degree_1_nodes": int(sum(H.degree(v) == 1 for v in H))}
print(res["tree_structure"], flush=True)

RHO = [0.5, 1, 2, 4, 6, 8, 10, 12, 16, 24]
def run(name, builder):
    if name in res["graphs"]: return  # resume: already computed in an earlier invocation (same seeds)
    runs = [stats(*builder(np.random.default_rng([7, s]))) for s in SEEDS]
    res["graphs"][name] = agg(runs); a = res["graphs"][name]
    print(name, "edges", a["edges"]["mean"], "meandeg", a["mean_degree"]["mean"], "d(g=.01)", a["d,T=10000,gamma=0.01"], "d(g=1)", a["d,T=10000,gamma=1.0"], "eigs<9.97", a["eigs_below_9.97"]["mean"], round(time.time() - t0), flush=True)
    json.dump(res, open("results_part2_effdim.json", "w"), indent=1)

for rho in RHO:
    m = int(rho * n)
    run(f"tree + random pairs, {rho}n added", lambda rng, m=m: (dedupe(np.vstack([te, rng.integers(0, n, (m, 2))])), None))
members = [np.flatnonzero(lin == l) for l in range(len(lsz))]; wl = np.where(lsz > 1, lsz, 0) / np.where(lsz > 1, lsz, 0).sum()
def lineage_pairs(rng, m):
    a = np.empty(m, int); b = np.empty(m, int); ls = rng.choice(len(lsz), m, p=wl)
    for l in np.unique(ls):
        ix = np.flatnonzero(ls == l); a[ix] = rng.choice(members[l], len(ix)); b[ix] = rng.choice(members[l], len(ix))
    return np.c_[a, b]
for rho in RHO:
    m = int(rho * n)
    run(f"tree + same-lineage pairs, {rho}n added", lambda rng, m=m: (dedupe(np.vstack([te, lineage_pairs(rng, m)])), None))
allsib = np.vstack([np.array([(k[i], k[j]) for i in range(len(k)) for j in range(i + 1, len(k))]) for k in kids.values() if len(k) > 1])
sibw = np.concatenate([np.full(len(k) * (len(k) - 1) // 2, 1 / len(k)) for k in kids.values() if len(k) > 1])
for q in [0.01, 0.03, 0.1, 0.3, 1.0]:
    run(f"tree + sibling cliques, pair prob {q}", lambda rng, q=q: (dedupe(np.vstack([te, allsib[rng.random(len(allsib)) < q]])), None))
run("tree + sibling cliques, pair prob 1.0, pair weight 1/size", lambda rng: (np.vstack([te, allsib]), np.r_[np.ones(len(te)), sibw]))
def sbm(rng, b, c, mix=0.1):
    lab = rng.integers(0, b, n); m = int(c * n / 2); mi = int(m * (1 - mix)); e = [rng.integers(0, n, (m - mi, 2))]
    order = np.argsort(lab); cnt = np.bincount(lab, minlength=b); start = np.r_[0, np.cumsum(cnt)[:-1]]
    bl = rng.choice(b, mi, p=cnt.astype(float) ** 2 / (cnt.astype(float) ** 2).sum())
    a = order[start[bl] + (rng.random(mi) * cnt[bl]).astype(int)]; d2 = order[start[bl] + (rng.random(mi) * cnt[bl]).astype(int)]
    return dedupe(np.vstack(e + [np.c_[a, d2]]))
for b in [5, 20, 100]:
    for c in [2, 8, 16, 24, 32, 48]:
        run(f"SBM, {b} blocks, mean degree {c}", lambda rng, b=b, c=c: (sbm(rng, b, c), None))
# kNN on attested-attribute vectors of the same nodes (real attributes, synthetic edges)
tier = lvl(n_df.tier, {"pilgrim": 0, "cicada": 1, "droog": 2, "roko": 3, "top": 4}); facts = lvl(n_df.facts, {"1_5": 0, "6_20": 1, "gt_20": 2})
cols = [tier, facts, SIG["payment"] + (n_df.fees == "gte_100").values, SIG["trading_volume_level"], SIG["social_level"], SIG["onchain_level"], SIG["trading_attested"]]
X = np.column_stack([[pc[v] for v in nodes] for pc in (pooled(cc, grp) for cc in cols)]); X = np.where(np.isnan(X), np.nanmean(X, 0), X); X = (X - X.mean(0)) / X.std(0)
res["knn_attributes"] = {"columns": ["tier", "facts", "fee level", "volume level", "social level", "on-chain level", "trading attested"],
                         "distinct_attribute_vectors": int(len(np.unique(np.round(X, 9), axis=0))), "note": "ties broken by seeded jitter of sd 1e-3"}
def knn(rng, k, with_tree):
    Z = X + 1e-3 * rng.standard_normal(X.shape); D = ((Z ** 2).sum(1)[:, None] + (Z ** 2).sum(1)[None] - 2 * Z @ Z.T); np.fill_diagonal(D, np.inf)
    nb = np.argpartition(D, k, 1)[:, :k]; e = np.c_[np.repeat(np.arange(n), k), nb.ravel()]
    return dedupe(np.vstack([te, e]) if with_tree else e), None
for k in [5, 10, 20, 40]:
    run(f"kNN on attributes alone, k={k}", lambda rng, k=k: knn(rng, k, False))
    run(f"tree + kNN on attributes, k={k}", lambda rng, k=k: knn(rng, k, True))
res["runtime_s"] = round(time.time() - t0, 1); json.dump(res, open("results_part2_effdim.json", "w"), indent=1); print("done", res["runtime_s"])
