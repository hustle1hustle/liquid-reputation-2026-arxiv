#!/usr/bin/env python3
"""Deterministic checks for the delegation rule and the two walks of the paper (Section 2, Appendix A.1,
Appendix F). Pure numpy, no data, runs in a second:

    python3 check_walk_delegation.py

It checks, on small fixtures:
  A. fanout-normalized delegation  s~(v) = s(v) + w s~(u)/F_u  (Lemma rule:conserved, bounded delegation
     amplification): root, one child, a fork, an early leaf, the complete F = 10, h = 3 tree at w = 1/2
     (descendant mass 0.875, total 1.875, printed 1.88; geometric inheritance 155 and 156; two-hop cut 1.75),
     w = 0, the two-hop bound w + w^2, and superposition over facts on a fixed forest.
  B. the incidence kernel of Definition def:uiw against the harness walk (row-normalized weighted adjacency,
     self-loops dropped, repeated edges summed, dangling rows dropping their mass, unnormalized seed):
     a two-person claim against a directed interaction, the lazy identity P_H = (I + P_adj)/2 on a symmetric
     dyadic graph and the damping change alpha' = alpha/(2 - alpha) it implies, an isolated agent, an agent
     with inflow only, an all-zero seed, the mass identity
         (1 - alpha)(|q|_1 - |r|_1) = alpha sum_i r_i (1 - s_i),  s_i = sum_j P_ij,
     the cut bound and the l1 contraction for the substochastic harness matrix, and scale invariance of ranks.
  C. the merged spawn node of the harness (one node with the summed sub-agent mass and a directed edge to the
     target): exact against sub-agents that each link only to the target, and not equal to the symmetric
     delegation tree that honest sub-agents use.

The harness functions build_W, ppr and rule_mult are restated below from rep-bench core/common.py so that
this file needs nothing outside the repository. If REP_BENCH_CORE points to that directory, the restated
versions are also checked against the originals.
"""
import os, sys
import numpy as np
import scipy.sparse as sp

ALPHA = 0.85
FAIL = []


def check(name, ok, detail=""):
    print(("ok    " if ok else "FAIL  ") + name + (("  " + detail) if detail else ""))
    if not ok:
        FAIL.append(name)


# ---------------- harness walk, restated from rep-bench core/common.py ----------------
def build_W(n, src, dst, wt):
    m = (src != dst) & (wt > 0)                      # self-loops and nonpositive weights dropped
    W = sp.csr_matrix((wt[m], (src[m], dst[m])), shape=(n, n))
    W.sum_duplicates()                               # repeated edges add their weights
    return W


def ppr(W, Q, alpha=ALPHA, tol=1e-14, maxit=100000):
    """r = (1-alpha) Q + alpha P^T r, P = row-normalised W; dangling rows drop mass (substochastic)."""
    rs = np.asarray(W.sum(1)).ravel()
    inv = np.where(rs > 0, 1 / np.maximum(rs, 1e-300), 0.0)
    WT = W.T.tocsr()
    Q = np.asarray(Q, float)
    r = (1 - alpha) * Q
    base = (1 - alpha) * Q
    scale = max(np.abs(base).max(), 1e-300)
    for _ in range(maxit):
        rn = base + alpha * (WT @ (r * inv))
        if np.abs(rn - r).max() < tol * scale:
            return rn
        r = rn
    return r


def rule_mult(rule, w, F_, h):
    """Total seed mass of a spawned tree (root mass 1) with fanout F_ and depth h; root included.
    a = geometric inheritance, b = fanout-normalized delegation, c = b with the two-hop cut."""
    if rule == "a":
        return sum((F_ * w) ** g for g in range(h + 1))
    if rule == "b":
        return sum(w ** g for g in range(h + 1))
    if rule == "c":
        return sum(w ** g for g in range(min(h, 2) + 1))
    raise ValueError(rule)


# ---------------- A. fanout-normalized delegation ----------------
def transport(parent, s, w, rule="b"):
    """parent[v] = delegator of v or -1; nodes listed parents first. Returns s~."""
    n = len(parent); st = np.array(s, float).copy()
    kids = [[] for _ in range(n)]
    for v, u in enumerate(parent):
        if u >= 0:
            kids[u].append(v)
    depth = np.zeros(n, int)
    for v in range(n):
        if parent[v] >= 0:
            depth[v] = depth[parent[v]] + 1
    if rule == "a":                                   # geometric inheritance: undivided, w^g per generation
        out = np.array(s, float).copy()
        for v in range(n):
            u, g = parent[v], 1
            while u >= 0:
                out[v] += w ** g * s[u]; u = parent[u]; g += 1
        return out
    # rule b (and c): process in order, each child gets w s~(u)/F_u; c drops fact mass more than two hops down
    if rule == "b":
        for v in range(n):
            u = parent[v]
            if u >= 0:
                st[v] = s[v] + w * st[u] / len(kids[u])
        return st
    # rule c by superposition: per fact, generation g >= 3 below its holder gets nothing
    out = np.array(s, float).copy()
    for h_ in range(n):
        if s[h_] == 0:
            continue
        e = np.zeros(n); e[h_] = s[h_]
        contrib = transport(parent, e, w, "b") - e
        anc_dist = np.full(n, -1)
        for v in range(n):
            u, g = v, 0
            while u >= 0 and u != h_:
                u = parent[u]; g += 1
            if u == h_:
                anc_dist[v] = g
        contrib[(anc_dist < 1) | (anc_dist > 2)] = 0
        out += contrib
    return out


def complete_tree(F_, h):
    parent = [-1]; frontier = [0]
    for _ in range(h):
        nf = []
        for a in frontier:
            for _ in range(F_):
                parent.append(a); nf.append(len(parent) - 1)
        frontier = nf
    return parent


def part_A():
    w = 0.5
    st = transport([-1], [1.0], w)
    check("A1 root alone keeps its mass", np.allclose(st, [1.0]))
    st = transport([-1, 0], [1.0, 0.0], w)
    check("A2 one child gets w", np.allclose(st, [1.0, 0.5]))
    st = transport([-1, 0, 0], [1.0, 0.0, 0.0], w)
    check("A3 fork splits w: (1, 1/4, 1/4), total 3/2", np.allclose(st, [1, .25, .25]) and np.isclose(st.sum(), 1.5))
    # early leaf: root -> {A, B}; A -> {A1, A2}; A1 -> {A11}; B is a leaf
    par = [-1, 0, 0, 1, 1, 3]
    st = transport(par, [1, 0, 0, 0, 0, 0], w)
    desc = st.sum() - 1
    check("A4 early leaf: descendant mass below sum_{g<=3} w^g", desc < 0.875 - 1e-12 and np.isclose(desc, 0.25 + 0.25 + 0.0625 + 0.0625 + 0.03125),
          "descendant mass %.4f" % desc)
    par = complete_tree(10, 3)
    one = np.zeros(len(par)); one[0] = 1
    stb = transport(par, one, w, "b"); sta = transport(par, one, w, "a"); stc = transport(par, one, w, "c")
    check("A5 complete F=10, h=3, w=1/2: descendant 0.875, total 1.875",
          np.isclose(stb.sum() - 1, 0.875) and np.isclose(stb.sum(), 1.875), "total %.4f" % stb.sum())
    check("A6 geometric inheritance: descendant 155, total 156", np.isclose(sta.sum() - 1, 155) and np.isclose(sta.sum(), 156))
    check("A7 two-hop cut: total 1.75 = 1 + w + w^2", np.isclose(stc.sum(), 1.75))
    check("A8 rule_mult matches the recurrence", all(np.isclose(rule_mult(r_, w, 10, 3), x.sum()) for r_, x in (("a", sta), ("b", stb), ("c", stc))))
    st0 = transport(par, one, 0.0, "b")
    check("A9 w = 0 leaves only the original seed", np.allclose(st0, one))
    # bound sum_{g<=h} w^g on random forests, and w + w^2 for the two-hop cut, any w
    rng = np.random.default_rng(0); ok = ok2 = True
    for _ in range(300):
        n = int(rng.integers(2, 60)); par = [-1] + [int(rng.integers(0, v)) for v in range(1, n)]
        ww = float(rng.uniform(0, 0.99)); e = np.zeros(n); e[0] = 1
        depth = 0
        for v in range(n):
            d, u = 0, v
            while par[u] >= 0:
                u = par[u]; d += 1
            depth = max(depth, d)
        b = transport(par, e, ww, "b").sum() - 1
        ok &= b <= sum(ww ** g for g in range(1, depth + 1)) + 1e-12 and b <= ww / (1 - ww) + 1e-12
        ok2 &= transport(par, e, ww, "c").sum() - 1 <= ww + ww ** 2 + 1e-12
    check("A10 random forests: descendant mass <= sum_{g=1}^{h} w^g <= w/(1-w)", bool(ok))
    check("A11 random forests: two-hop cut <= w + w^2", bool(ok2))
    # superposition on a fixed forest
    par = [-1, 0, 0, 1, 1, 3, 2]; s1 = rng.random(7); s2 = rng.random(7)
    check("A12 superposition: s~(s1 + s2) = s~(s1) + s~(s2)",
          np.allclose(transport(par, s1 + s2, w), transport(par, s1, w) + transport(par, s2, w)))
    # normalization: q = s~/|s~|_1 has unit sum and is not a conserved stock
    q = stb / stb.sum()
    check("A13 normalized perspective has unit sum while |s~|_1 = 1.875 for one unit bought", np.isclose(q.sum(), 1) and stb.sum() > 1.8)


# ---------------- B. incidence kernel against the harness walk ----------------
def incidence_P(n, claims, weights):
    """Definition F.1: claims = list of participant lists. Dangling rows self-loop."""
    B = np.zeros((n, len(claims)))
    for f, part in enumerate(claims):
        B[part, f] = 1
    we = np.asarray(weights, float); z = B.sum(0)
    deg = B @ we
    P = np.zeros((n, n))
    for a in range(n):
        if deg[a] == 0:
            P[a, a] = 1
        else:
            P[a] = (B[a] * we / deg[a]) @ (B / z).T
    return P


def fixed_point(P, q, alpha=ALPHA):
    return np.linalg.solve(np.eye(len(q)) - alpha * P.T, (1 - alpha) * q)


def harness_P(W):
    W = W.toarray(); rs = W.sum(1)
    return np.divide(W, rs[:, None], out=np.zeros_like(W), where=rs[:, None] > 0)


def part_B():
    # B1: one two-person claim against one directed interaction a -> b
    PH = incidence_P(2, [[0, 1]], [1.0])
    check("B1 two-person claim: rows (1/2, 1/2)", np.allclose(PH, [[.5, .5], [.5, .5]]))
    Pd = harness_P(build_W(2, np.array([0]), np.array([1]), np.array([1.0])))
    check("B2 directed interaction a->b: harness row a = (0, 1), row b dangling (0, 0)", np.allclose(Pd, [[0, 1], [0, 0]]))
    # B3: symmetric dyadic graph, no isolates: P_H = (I + P_adj)/2 and the damping change
    rng = np.random.default_rng(1)
    n = 7; edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 0), (0, 3), (2, 5)]
    wts = rng.uniform(0.5, 2.0, len(edges))
    PH = incidence_P(n, [list(e) for e in edges], wts)
    src = np.r_[[a for a, b in edges], [b for a, b in edges]]; dst = np.r_[[b for a, b in edges], [a for a, b in edges]]
    Padj = harness_P(build_W(n, src, dst, np.r_[wts, wts]))
    check("B3 symmetric dyadic graph: incidence kernel = (I + P_adj)/2", np.allclose(PH, (np.eye(n) + Padj) / 2))
    q = rng.random(n); q /= q.sum()
    rH = fixed_point(PH, q, ALPHA)
    a2 = ALPHA / (2 - ALPHA)
    check("B4 same fixed point after the damping change alpha' = alpha/(2-alpha) = %.4f" % a2,
          np.allclose(rH, fixed_point(Padj, q, a2)))
    check("B5 at equal damping the two fixed points differ", not np.allclose(rH, fixed_point(Padj, q, ALPHA)),
          "max |diff| %.3g" % np.abs(rH - fixed_point(Padj, q, ALPHA)).max())
    # detailed balance of the incidence kernel (positive-degree part); restart breaks it in general
    deg = np.zeros(n)
    for (a, b), x in zip(edges, wts):
        deg[a] += x; deg[b] += x
    check("B6 incidence kernel is reversible: d_i P(i,j) = d_j P(j,i)", np.allclose(deg[:, None] * PH, (deg[:, None] * PH).T))
    # B7-B9: isolated agent, inflow only, all-zero seed
    W = build_W(3, np.array([0]), np.array([1]), np.array([1.0]))          # 0 -> 1, agent 2 isolated
    q = np.array([0.2, 0.3, 0.5]); r = ppr(W, q)
    PH3 = incidence_P(3, [[0, 1]], [1.0])                                  # F.1 with agent 2 dangling
    rH3 = fixed_point(PH3, q)
    check("B7 isolated agent: F.1 gives r = q, harness gives (1-alpha) q", np.isclose(rH3[2], q[2]) and np.isclose(r[2], (1 - ALPHA) * q[2]))
    check("B8 inflow only (agent 1): harness r = (1-alpha) q + alpha * inflow",
          np.isclose(r[1], (1 - ALPHA) * q[1] + ALPHA * r[0]))
    check("B9 all-zero seed gives zero standing everywhere", np.allclose(ppr(W, np.zeros(3)), 0))
    # B10-B13: random substochastic harness graphs
    ok_id = ok_cut = ok_con = ok_rank = True
    for t in range(200):
        n = int(rng.integers(3, 25)); m = int(rng.integers(1, 4 * n))
        src = rng.integers(0, n, m); dst = rng.integers(0, n, m); wt = rng.integers(1, 4, m).astype(float)
        W = build_W(n, src, dst, wt); P = harness_P(W); s_ = P.sum(1)
        q = rng.random(n) * (rng.random(n) < 0.6) * 3.0
        r = ppr(W, q)
        lhs = (1 - ALPHA) * (q.sum() - r.sum()); rhs = ALPHA * np.sum(r * (1 - s_))
        ok_id &= np.isclose(lhs, rhs, atol=1e-10)
        S = rng.random(n) < 0.4
        cut = sum(r[u] * P[u, v] for u in range(n) for v in range(n) if (not S[u]) and S[v])
        ok_cut &= r[S].sum() <= q[S].sum() + ALPHA / (1 - ALPHA) * cut + 1e-10
        x, y = rng.normal(size=n), rng.normal(size=n)
        ok_con &= np.abs(P.T @ (x - y)).sum() <= np.abs(x - y).sum() + 1e-12
        ok_rank &= np.array_equal(np.argsort(-r, kind="stable"), np.argsort(-ppr(W, 7.3 * q), kind="stable"))
    check("B10 mass identity (1-alpha)(|q|-|r|) = alpha sum r_i (1 - s_i) on substochastic P", bool(ok_id))
    check("B11 cut bound holds for the substochastic harness matrix", bool(ok_cut))
    check("B12 |P^T v|_1 <= |v|_1, so the harness map is an alpha-contraction", bool(ok_con))
    check("B13 scaling the seed scales every score and leaves ranks unchanged", bool(ok_rank))
    # B14: a repeated edge adds weight, a self-loop is dropped
    W = build_W(3, np.array([0, 0, 0, 1]), np.array([1, 1, 2, 1]), np.ones(4))
    check("B14 repeated edges sum (0->1 weight 2), self-loops dropped (1->1)", np.isclose(W[0, 1], 2) and W[1, 1] == 0)


# ---------------- C. the merged spawn node ----------------
def part_C():
    rng = np.random.default_rng(2)
    n_h = 40                                                            # honest part: a random symmetric graph
    e = [(i, int(rng.integers(0, i))) for i in range(1, n_h)] + [tuple(rng.integers(0, n_h, 2)) for _ in range(30)]
    hs = np.array([a for a, b in e] + [b for a, b in e]); hd = np.array([b for a, b in e] + [a for a, b in e])
    qh = rng.random(n_h) * (rng.random(n_h) < 0.5) * 2
    m, F_, h, w = 3, 3, 3, 0.5
    T = n_h; syb = np.arange(n_h + 1, n_h + 1 + m)
    hon = rng.permutation(n_h)[:2]
    c_src = np.r_[syb, np.full(m, T), hon]; c_dst = np.r_[np.full(m, T), syb, syb[:2]]
    par = complete_tree(F_, h); nsub = len(par) - 1
    one = np.zeros(len(par)); one[0] = 1
    sub_mass = transport(par, one, w, "b")[1:]                          # masses of the sub-agents below a unit fact at T
    base_n = n_h + 1 + m

    def solve(extra_src, extra_dst, nn, qx):
        W = build_W(nn, np.r_[hs, c_src, extra_src], np.r_[hd, c_dst, extra_dst], np.ones(len(hs) + len(c_src) + len(extra_src)))
        q = np.zeros(nn); q[:n_h] = qh; q[T] = 1.0; q[base_n:] = qx
        return ppr(W, q)

    # (i) merged node with a directed edge to the target (harness add_coalition / structure)
    r_merged = solve(np.array([base_n]), np.array([T]), base_n + 1, np.array([sub_mass.sum()]))
    # (ii) every sub-agent a separate node with a directed edge to the target only
    ids = base_n + np.arange(nsub)
    r_star = solve(ids, np.full(nsub, T), base_n + nsub, sub_mass)
    # (iii) symmetric delegation tree below the target (the convention for honest sub-agents)
    tid = np.r_[T, ids]; ch = np.arange(1, nsub + 1)
    pp = np.array(par)
    r_tree = solve(np.r_[tid[ch], tid[pp[ch]]], np.r_[tid[pp[ch]], tid[ch]], base_n + nsub, sub_mass)
    out = np.arange(base_n)                                             # agents outside the spawned block
    check("C1 merged node exact against directed-only sub-agents: target and every outside score",
          np.allclose(r_merged[out], r_star[out]))
    check("C2 merged node exact: block mass", np.isclose(r_merged[base_n:].sum(), r_star[base_n:].sum()))
    d = r_tree[T] / r_merged[T]
    check("C3 symmetric delegation tree changes the target's score (merge is not exact for it)", not np.isclose(d, 1.0),
          "target score tree/merged = %.3f" % d)
    check("C4 honest scores do not depend on the wiring inside the coalition (no edge leaves it)",
          np.allclose(r_tree[:n_h], r_merged[:n_h]))


def cross_check_harness():
    core = os.environ.get("REP_BENCH_CORE")
    if not core:
        print("skip  harness cross-check (set REP_BENCH_CORE to rep-bench/core to run it)")
        return
    sys.path.insert(0, core)
    import common as C                                                  # noqa: E402
    rng = np.random.default_rng(3)
    n, m = 30, 90
    src = rng.integers(0, n, m); dst = rng.integers(0, n, m); wt = rng.integers(1, 3, m).astype(float)
    q = rng.random(n)
    W1, W2 = build_W(n, src, dst, wt), C.build_W(n, src, dst, wt)
    check("X1 build_W matches rep-bench", np.allclose(W1.toarray(), W2.toarray()))
    check("X2 ppr matches rep-bench (tol 1e-6 there)", np.allclose(ppr(W1, q), C.ppr(W2, q, tol=1e-12, maxit=5000), rtol=1e-8))
    check("X3 rule_mult matches rep-bench", all(np.isclose(rule_mult(r_, w, F_, h), C.rule_mult(r_, w, F_, h))
                                                for r_ in "abc" for w in (0.25, 0.5, 0.75) for F_ in (1, 2, 10) for h in range(5)))


if __name__ == "__main__":
    part_A(); part_B(); part_C(); cross_check_harness()
    print("\n%d failed" % len(FAIL) if FAIL else "\nall checks passed")
    sys.exit(1 if FAIL else 0)
