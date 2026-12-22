"""Open problem 2: spectral effective dimension of the real REP Web invite forest.

REAL-DERIVED, PSEUDONYMIZED for REP Web (read through rep_graphs.load_rep_web); the SYNTHETIC
graph (invite + endorse, undirected) is computed alongside for comparison. Writes aggregates only.

Effective dimension of Valko et al. (2014), spectral bandits:
    d = max { i : (i - 1) * lambda_i <= T / log(1 + T / lam) }
with lambda_1 <= ... <= lambda_n the eigenvalues of L + lam * I, L the combinatorial Laplacian of
the undirected graph, T the horizon and lam the regularizer. (i - 1) * lambda_i is nondecreasing,
so d is found by bisection on i given the eigenvalue count N(x) = #{mu_i < x}. For a forest N(x)
is exact and O(n) by Sylvester inertia with leaf-to-root elimination (Jacobs and Trevisan, 2011);
other graphs are diagonalised densely.

Reported for the whole graph and for its largest connected component, so the share of d that comes
from disconnection (one zero eigenvalue per component) is visible, and next to sqrt(T): the
SpectralUCB regret bound scales roughly as d sqrt(T) up to logarithmic factors, so it is
informative only where d is well below sqrt(T).

Smoothness. The bound also needs the reward to be smooth on the graph. For the outcome "invites
someone after 2026-W39" on the forest at that week, the Dirichlet ratio y'Ly / y'y is compared with
200 permutations of y over the same users, both unrestricted and within degree bins. Inviters are
hubs, so the unrestricted null mostly measures that; the degree-binned null asks whether the outcome
is rougher than its degree profile alone implies.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np

from rep_graphs import load_rep_web, load_synthetic

HERE = Path(__file__).resolve().parent
HORIZONS = [1_000, 10_000, 100_000]
LAMS = [0.01, 1.0]


def forest_counter(U: nx.Graph):
    """N(x) = number of Laplacian eigenvalues below x, for a forest, by tree elimination."""
    order, parent = [], {}
    for comp in nx.connected_components(U):
        r = next(iter(comp))
        parent[r] = None
        for a, b in nx.bfs_edges(U, r):
            parent[b] = a
        order += [r] + [b for _, b in nx.bfs_edges(U, r)]
    pos = {v: i for i, v in enumerate(order)}
    par = np.array([-1 if parent[v] is None else pos[parent[v]] for v in order])
    deg = np.array([U.degree(v) for v in order], float)

    def count(x: float) -> int:
        a = deg - x
        cut = np.zeros(len(order), bool)  # parent fixed at -1/2 after a zero child (Jacobs-Trevisan)
        for v in range(len(order) - 1, 0, -1):
            p = par[v]
            if p < 0 or cut[v] or cut[p]:
                continue
            if a[v] == 0:
                a[v], a[p] = 2.0, -0.5
                cut[p] = True  # p no longer takes updates and is detached from its own parent
            else:
                a[p] -= 1.0 / a[v]
        return int((a < 0).sum())

    return count, len(order)


def dense_counter(U: nx.Graph):
    mu = np.linalg.eigvalsh(nx.laplacian_matrix(U).astype(float).toarray())
    return (lambda x: int(np.searchsorted(mu, x, side="left"))), len(mu)


def eff_dim(count, n: int, T: int, lam: float) -> int:
    c = T / np.log1p(T / lam)
    ok = lambda i: i == 1 or count(c / (i - 1) - lam + 1e-9) >= i
    lo, hi = 1, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid - 1)
    return lo


def report(U: nx.Graph) -> dict:
    giant = U.subgraph(max(nx.connected_components(U), key=len))
    out = {"nodes": U.number_of_nodes(), "edges": U.number_of_edges(),
           "components": nx.number_connected_components(U), "largest_component": giant.number_of_nodes()}
    for name, G in (("graph", U), ("largest_component", giant)):
        count, n = forest_counter(G) if nx.is_forest(G) else dense_counter(G)
        out[name] = {}
        for T in HORIZONS:
            for lam in LAMS:
                d = eff_dim(count, n, T, lam)
                out[name][f"T={T},lam={lam}"] = {"d": d, "d_over_n": round(d / n, 4),
                                                 "sqrt_T": round(T ** 0.5, 1), "d_below_sqrt_T": bool(d < T ** 0.5)}
    return out


def smoothness(path, T="2026-W39", draws=200, seed=0) -> dict:
    from rep_graphs import rep_web_tables
    nodes, edges = rep_web_tables(path)
    pre, post = edges[edges.invite_week <= T], edges[edges.invite_week > T]
    present = nodes[~nodes.user_pid.isin(edges.child_pid) | nodes.user_pid.isin(pre.child_pid)].user_pid
    U = nx.Graph()
    U.add_nodes_from(present)
    U.add_edges_from(zip(pre.parent_pid, pre.child_pid))
    order = list(U.nodes)
    L = nx.laplacian_matrix(U, nodelist=order).astype(float)
    y = np.isin(order, post.parent_pid.unique()).astype(float)
    ratio = lambda v: float(v @ (L @ v) / (v @ v))
    rng = np.random.default_rng(seed)
    deg = np.asarray(L.diagonal()).ravel()
    bins = np.digitize(np.log1p(deg), np.linspace(0, np.log1p(deg.max()) + 1e-9, 25))
    groups = [np.flatnonzero(bins == b) for b in np.unique(bins)]

    def binned_perm():
        v = y.copy()
        for g in groups:
            v[g] = rng.permutation(y[g])
        return v

    obs = ratio(y)
    out = {"T": T, "users": len(order), "positives": int(y.sum()), "dirichlet_ratio": round(obs, 4)}
    for name, draw in (("unrestricted", lambda: rng.permutation(y)), ("degree_binned", binned_perm)):
        null = np.array([ratio(draw()) for _ in range(draws)])
        out[name] = {"null_mean": round(float(null.mean()), 4),
                     "null_q05": round(float(np.quantile(null, 0.05)), 4),
                     "null_q95": round(float(np.quantile(null, 0.95)), 4),
                     "share_of_null_at_or_above_observed": round(float((null >= obs).mean()), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None, help="REP Web directory (else REP_WEB_DIR or graphs/rep_web/)")
    a = ap.parse_args()
    real = load_rep_web(a.path).to_undirected()
    syn = nx.Graph(load_synthetic().to_undirected())
    syn.remove_nodes_from([v for v, t in syn.nodes(data="node_type") if t not in (None, "user")])
    res = {"label": "REP Web: REAL-DERIVED, pseudonymized, aggregates only. rep-synth: SYNTHETIC.",
           "definition": "d = max{i : (i-1) lambda_i <= T / log(1 + T/lam)}, lambda_i eigenvalues of L + lam I (Valko et al. 2014)",
           "rep_web_invite_forest": report(nx.Graph(real)), "rep_synth_user_graph": report(syn),
           "outcome_smoothness": smoothness(a.path)}
    (HERE / "effective_dimension.json").write_text(json.dumps(res, indent=2) + "\n")
    for k in ("rep_web_invite_forest", "rep_synth_user_graph"):
        r = res[k]
        print(k, {x: r[x] for x in ("nodes", "edges", "components", "largest_component")})
        for part in ("graph", "largest_component"):
            print("  ", part, {t: (v["d"], v["sqrt_T"]) for t, v in r[part].items()})
    print("smoothness", res["outcome_smoothness"])


if __name__ == "__main__":
    main()
