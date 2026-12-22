"""Round 3 shared graph construction. REAL-DERIVED, pseudonymized; aggregates only, never prints ids.
Loader and sibling-pooling quotient:
payment = fees in {lt_100, gte_100}; fees == suppressed -> NaN. Pooling: for every node v of degree > 1,
its leaf neighbours are merged into ONE node (the first kept); pooled payment = mean of the observed
payments of the merged leaves (NaN if none observed), weight = number of merged leaves."""
import os, sys, numpy as np, pandas as pd, networkx as nx, scipy.sparse as sp
sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core")))
import datapaths
R = datapaths.forest_prefix()   # the REP Web data directory (--data-dir); stops with a message on first use if absent

def load():
    n = pd.read_parquet(R + "nodes_user.parquet"); e = pd.read_parquet(R + "edges_invited_by.parquet")
    s = n["fees"]; v = s.isin(["lt_100", "gte_100"]).astype(float); v[s == "suppressed"] = np.nan
    pay = v.values
    idx = pd.Series(np.arange(len(n)), index=n.user_pid)
    c = idx.reindex(e.child_pid).values; p = idx.reindex(e.parent_pid).values
    ok = ~(np.isnan(c) | np.isnan(p))
    return pay, c[ok].astype(int), p[ok].astype(int), len(n)

def forest():
    pay, c, p, N = load()
    U = nx.Graph(); U.add_nodes_from(range(N)); U.add_edges_from(zip(p, c))
    nkids = np.bincount(p, minlength=N)  # raw fanout (invitees)
    return U, pay, nkids, set(c.tolist())

def quotient(G, pay):
    """Panel quotient plus pooled attributes. Returns H, pooled payment dict, weight dict."""
    H = nx.Graph(); H.add_nodes_from(G)
    f = {v: pay[v] for v in G}; w = {v: 1 for v in G}
    for v in list(G):
        leaves = [u for u in G[v] if G.degree(u) == 1 and G.degree(v) > 1]
        if len(leaves) > 1:
            vals = np.array([pay[u] for u in leaves]); obs = vals[~np.isnan(vals)]
            f[leaves[0]] = float(obs.mean()) if len(obs) else np.nan; w[leaves[0]] = len(leaves)
            for u in leaves[1:]: H.remove_node(u); f.pop(u); w.pop(u)
    H.add_edges_from((a, b) for a, b in G.edges() if a in H and b in H)
    return H, f, w

def giant(U):
    return U.subgraph(max(nx.connected_components(U), key=len)).copy()

def tree_features(G, root, nkids, w):
    """degree, depth, weighted subtree size, log(1+raw fanout) on a tree G (dict keyed by node)."""
    depth = {root: 0}; order = [root]; par = {root: None}
    for a, b in nx.bfs_edges(G, root): depth[b] = depth[a] + 1; par[b] = a; order.append(b)
    sub = {v: w.get(v, 1) for v in G}
    for v in reversed(order):
        if par[v] is not None: sub[par[v]] += sub[v]
    fan = {v: (0 if w.get(v, 1) > 1 else nkids[v]) if v in range(len(nkids)) else 0 for v in G}
    return depth, sub, fan

def lap(G, nodes):
    return nx.laplacian_matrix(G, nodelist=nodes).astype(float).tocsc()
