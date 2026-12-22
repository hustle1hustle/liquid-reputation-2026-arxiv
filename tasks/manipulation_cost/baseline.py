"""Q1, cost of manipulation: minimum spend for a coalition to lift a target into the top 1%.

SYNTHETIC. Graph = rep-synth endorsement edges (giver -> receiver), oracle tiers (no noise).

Attack. A coalition of m sybil accounts joins. Each sybil endorses the target and up to 10 other
sybils, and the target endorses every sybil back (a link farm). On top, g honest accounts each add
one attack edge. Endpoint rule: `sybil` (each attack edge endorses a sybil, assigned round robin)
or `target` (each attack edge endorses the target directly); both are run. Attack-edge sources are
drawn uniformly from honest accounts other than the target, once per (target, g, seed), and reused
for every m and both endpoint rules. Every sybil holds one travel claim at the same tier k in
{0 (none), 1, 2, 3, 4}. Spend is m * spend_floor_usd(k) (tasks/TIERS.md): a lower bound on outlay,
not net cost; value consumed and resale are not subtracted. Spend excludes claims the target
already holds. Control (*_ctrl): the same attacks with the target's own claims zeroed.

Rankers:
  raw_pagerank         PageRank, teleport uniform over all accounts, sybils included
  verified_context     naive PPR on attested teleport: teleport = sum of tiers
  floor_weighted       naive PPR on attested teleport: teleport = USD floor of travel + AI claims
  trustrank_random     PPR, teleport uniform over 100 honest seeds drawn at random per seed
  axiom1_verified      axiom-faithful, 1-hop, mass = sum of tiers
  axiom1_floor         axiom-faithful, 1-hop, mass = USD floor
  axiom3_verified      axiom-faithful, capped multi-hop (3 forwarding hops), mass = sum of tiers
  axiom3_floor         axiom-faithful, capped multi-hop, mass = USD floor
Axiom-faithful (definition in README.md): mass moves in hops with share
beta = 0.85; at hop 0 an account with out-edges forwards beta * a(v) split over its out-edges;
at later hops it forwards at most beta * min(inflow, a(v)); what is not forwarded is kept; score =
mass kept. 1-hop forwards at hop 0 only.

Metric. For each target: the minimum spend over the (m, k) grid at which the target ranks in the
top 1% of honest accounts (fewer than 1% strictly above it). inf if no grid point reaches it.
Targets: 50 per seed, one per rank stratum of raw PageRank, excluding accounts already in the top
1% under any ranker. 10 seeds. Reported: median and IQR over the 500 (target, seed) pairs.

PPR is linear in the teleport vector (with dangling mass returned to the teleport the solution is
proportional to (I - a P^T)^-1 s), so each structure needs one sparse solve; tiers are linear
combinations. The axiom rankers are not linear (min), so they are iterated per tier.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from rep_graphs import TIER_COLS, synthetic_tables
from rep_graphs.experiment import ladder_usd, quantiles, save_results, spend_floor_usd

HERE = Path(__file__).resolve().parent
ALPHA = 0.85
BETA = 0.85
AXIOM_HOPS = {"axiom1": 1, "axiom3": 3}
G_GRID = [0, 1, 5, 20, 100]
M_GRID = [1, 3, 10, 30, 100]
K_GRID = [0, 1, 2, 3, 4]
ENDPOINTS = ["sybil", "target"]
RING_OUT = 10
N_TARGETS = 50
N_TRUST_SEEDS = 100
TOP = 0.01
BUDGETS = [0, 50, 500, 1_000, 5_000, 25_000, 100_000, 500_000, 2_500_000]
PRICED = ["verified_context", "floor_weighted", "axiom1_verified", "axiom1_floor",
          "axiom3_verified", "axiom3_floor"]
METHODS = ["raw_pagerank", "trustrank_random"] + PRICED + [p + "_ctrl" for p in PRICED]
LAD = ladder_usd("travel")


def base():
    nodes, edges, _ = synthetic_tables()
    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    assert (nodes["node_id"].to_numpy() == np.arange(len(nodes))).all()
    e = edges[edges["type"] == "endorse"]
    src, dst = e["src"].to_numpy(), e["dst"].to_numpy()
    mass = nodes[TIER_COLS].sum(axis=1).to_numpy(float)
    floor = (nodes["travel_tier"].map(LAD) + nodes["ai_tier"].map(ladder_usd("ai"))).to_numpy(float)
    return len(nodes), src, dst, mass, floor


def transition(n_tot, src, dst):
    out = np.bincount(src, minlength=n_tot).astype(float)
    PT = sp.csr_matrix((1.0 / out[src], (dst, src)), shape=(n_tot, n_tot))
    return PT, out > 0


def solve(PT, S):
    """X = (I - a P^T)^-1 S (dangling rows leak)."""
    A = (sp.identity(PT.shape[0], format="csc") - ALPHA * PT.tocsc()).tocsc()
    return splu(A).solve(S)


def axiom(PT, has_out, A, hops):
    """Axiom-faithful scores for each column of attested mass A (n x c)."""
    ho = has_out[:, None]
    y = A.copy()
    kept = np.zeros_like(A)
    for _ in range(hops):
        f = BETA * np.minimum(y, A) * ho
        kept += y - f
        y = PT @ f
    return kept + y


def in_top(scores, n_h, t):
    """True if fewer than TOP * n_h honest accounts score strictly above target t."""
    s = scores[:n_h]
    thr = s[t] * (1 + 1e-9) + 1e-300
    return int((s > thr).sum()) < TOP * n_h and s[t] > 0


def honest_scores(PT, has_out, mass, floor, trust):
    n = len(mass)
    X = solve(PT, np.column_stack([np.ones(n), mass, floor, trust]))
    cols = [X[:, j] for j in range(4)]
    for hops in AXIOM_HOPS.values():
        Y = axiom(PT, has_out, np.column_stack([mass, floor]), hops)
        cols += [Y[:, 0], Y[:, 1]]
    return cols


def run_seed(seed, n_h, src0, dst0, mass, floor):
    rng = np.random.default_rng(1000 + seed)
    trust = np.zeros(n_h)
    trust[rng.choice(n_h, N_TRUST_SEEDS, replace=False)] = 1.0
    PT0, ho0 = transition(n_h, src0, dst0)
    cols = honest_scores(PT0, ho0, mass, floor, trust)
    already = np.zeros(n_h, bool)
    for col in cols:
        already |= col >= np.quantile(col, 1 - TOP)
    raw0 = cols[0] + 1e-15 * rng.random(n_h)  # random tie-break inside strata
    order = [v for v in np.argsort(raw0) if not already[v]]
    strata = np.array_split(np.array(order), N_TARGETS)
    targets = [int(rng.choice(s)) for s in strata]

    best = {ep: {meth: {g: [] for g in G_GRID} for meth in METHODS} for ep in ENDPOINTS}
    reach = {}
    for t in targets:
        pool = np.delete(np.arange(n_h), t)
        for g in G_GRID:
            gsrc = rng.choice(pool, g, replace=False) if g > 0 else np.zeros(0, int)
            per_m = {ep: {meth: [] for meth in METHODS} for ep in ENDPOINTS}
            for m in M_GRID:
                n_tot = n_h + m
                syb = np.arange(n_h, n_tot)
                es, ed = [src0, syb, np.full(m, t)], [dst0, np.full(m, t), syb]
                k_out = min(RING_OUT, m - 1)
                if k_out > 0:
                    for i, s in enumerate(syb):
                        es.append(np.full(k_out, s)); ed.append(rng.choice(np.delete(syb, i), k_out, replace=False))
                farm_src, farm_dst = np.concatenate(es), np.concatenate(ed)
                for ep in ENDPOINTS:
                    if g > 0:
                        tgt = syb[np.arange(g) % m] if ep == "sybil" else np.full(g, t)
                        src, dst = np.r_[farm_src, gsrc], np.r_[farm_dst, tgt]
                    else:
                        src, dst = farm_src, farm_dst
                    PT, ho = transition(n_tot, src, dst)
                    pad = lambda v: np.r_[v, np.zeros(m)]
                    e_t = np.zeros(n_tot); e_t[t] = 1.0
                    ind = np.r_[np.zeros(n_h), np.ones(m)]
                    X = solve(PT, np.column_stack([pad(np.ones(n_h)), pad(mass), pad(floor), pad(trust), ind, e_t]))
                    h1, hv, hf, ht, xs, xt = (X[:, j] for j in range(6))
                    ok = {("raw_pagerank", 0): in_top(h1 + xs, n_h, t), ("trustrank_random", 0): in_top(ht, n_h, t)}
                    for k in K_GRID:
                        lam = LAD[k]
                        ok[("verified_context", k)] = in_top(hv + k * xs, n_h, t)
                        ok[("floor_weighted", k)] = in_top(hf + lam * xs, n_h, t)
                        ok[("verified_context_ctrl", k)] = in_top(hv - mass[t] * xt + k * xs, n_h, t)
                        ok[("floor_weighted_ctrl", k)] = in_top(hf - floor[t] * xt + lam * xs, n_h, t)
                    # axiom rankers: columns = (verified, floor) x (normal, control) x tiers
                    A, keys = [], []
                    for k in K_GRID:
                        for name, base_m, sv in (("verified", mass, float(k)), ("floor", floor, float(LAD[k]))):
                            for ctrl in (False, True):
                                a = np.r_[base_m, np.full(m, sv)]
                                if ctrl:
                                    a = a.copy(); a[t] = 0.0
                                A.append(a); keys.append((name, k, ctrl))
                    A = np.column_stack(A)
                    for lab, hops in AXIOM_HOPS.items():
                        Y = axiom(PT, ho, A, hops)
                        for j, (name, k, ctrl) in enumerate(keys):
                            ok[(f"{lab}_{name}" + ("_ctrl" if ctrl else ""), k)] = in_top(Y[:, j], n_h, t)
                    for (meth, k), v in ok.items():
                        reach[(ep, meth, g, m, k)] = reach.get((ep, meth, g, m, k), 0) + int(v)
                    for meth in METHODS:
                        ks = [0] if meth in ("raw_pagerank", "trustrank_random") else K_GRID
                        costs = [m * spend_floor_usd(k) for k in ks if ok[(meth, k)]]
                        per_m[ep][meth].append(min(costs) if costs else np.inf)
            for ep in ENDPOINTS:
                for meth in METHODS:
                    best[ep][meth][g].append(min(per_m[ep][meth]))
    return best, reach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    t0 = time.time()
    n_h, src0, dst0, mass, floor = base()
    PT0, ho0 = transition(n_h, src0, dst0)
    X0 = solve(PT0, np.column_stack([np.ones(n_h), mass, floor]))
    outdeg = np.bincount(src0, minlength=n_h)
    mech = {"share_no_out_edges": round(float((outdeg == 0).mean()), 4),
            "share_one_out_edge": round(float((outdeg == 1).mean()), 4),
            "link_farm_multiplier_1_over_1_minus_alpha_sq": round(1 / (1 - ALPHA ** 2), 3),
            "top1_threshold_over_mean_score": {nm: round(float(np.quantile(X0[:, j], 1 - TOP) / X0[:, j].mean()), 3)
                                               for j, nm in enumerate(["raw_pagerank", "verified_context", "floor_weighted"])}}
    print("mechanism:", mech)
    pooled = {ep: {m: {g: [] for g in G_GRID} for m in METHODS} for ep in ENDPOINTS}
    reach_tot = {}
    for seed in range(args.seeds):
        best, reach = run_seed(seed, n_h, src0, dst0, mass, floor)
        for ep in ENDPOINTS:
            for m in METHODS:
                for g in G_GRID:
                    pooled[ep][m][g] += best[ep][m][g]
        for key, v in reach.items():
            reach_tot[key] = reach_tot.get(key, 0) + v
        print(f"seed {seed} done ({time.time() - t0:.0f} s)")

    n_pairs = args.seeds * N_TARGETS
    summary = {ep: {m: {str(g): quantiles(pooled[ep][m][g]) for g in G_GRID} for m in METHODS} for ep in ENDPOINTS}
    budget = {ep: {m: {str(g): {str(b): round(float(np.mean(np.array(pooled[ep][m][g]) <= b)), 4) for b in BUDGETS}
                       for g in G_GRID} for m in METHODS} for ep in ENDPOINTS}
    grid = [{"endpoint": ep, "method": meth, "g": g, "m": m, "tier": k, "spend_floor_usd": m * spend_floor_usd(k),
             "share_top1": round(v / n_pairs, 4)} for (ep, meth, g, m, k), v in sorted(reach_tot.items())]

    print("\nminimum spend_floor_usd to reach the top 1%: median, share reached at $0 (SYNTHETIC)")
    for ep in ENDPOINTS:
        print(f"endpoint = {ep}")
        for m in METHODS:
            cells = "  ".join(f"g={g}: {summary[ep][m][str(g)]['median']} / {budget[ep][m][str(g)]['0']:.3f}" for g in G_GRID)
            print(f"  {m:<24} {cells}")
    save_results(HERE, {
        "status": "synthetic, untested on real data",
        "setup": {"alpha": ALPHA, "axiom_beta": BETA, "axiom_hops": AXIOM_HOPS, "g_grid": G_GRID, "m_grid": M_GRID,
                  "tier_grid": K_GRID, "endpoints": ENDPOINTS, "ring_out": RING_OUT, "targets_per_seed": N_TARGETS,
                  "seeds": args.seeds, "trustrank_seeds": N_TRUST_SEEDS, "top": TOP,
                  "spend_floor_usd_by_tier": {k: spend_floor_usd(k) for k in K_GRID},
                  "spend_floor_usd_note": "lower bound on outlay, not net cost; value consumed and resale are not subtracted",
                  "unreached": "null median/quartile = not reached anywhere on the (m, tier) grid"},
        "mechanism": mech,
        "control_note": "*_ctrl = target's own claims zeroed; spend never includes claims the target already holds",
        "min_spend_to_top1": summary,
        "share_reached_within_budget": budget,
        "grid_share_top1": grid,
    })
    print(f"wrote results.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
