"""Acquire-versus-burn boundary: simulation against the closed form x(1/p + lambda tau) = C.

SYNTHETIC. An attacker acquires one identity at cost C and burns it: it transacts with the
identity's gates and extracts x per accepted interaction until the gates stop accepting.

  C       acquisition cost of the identity, USD (default: the tier-2 floor, $1,000).
  x       value extracted per accepted interaction, USD.
  p       probability that any one interaction is detected.
  lambda  interaction rate, interactions per unit time (1).
  tau     revocation delay: time for a revocation to cross one edge of the graph.

Simulation. The burner identity is a random account v of rep-synth with at least one neighbour in
the undirected invite + endorse graph. Its gates are its neighbours ("1-hop") or everything
within two hops ("2-hop"). Interactions arrive at rate lambda, each with a gate drawn uniformly.
Until the first detection every interaction is accepted (the number of interactions up to and
including the detected one is geometric with mean 1/p). At detection the revocation starts at v
and travels along edges: a gate at hop distance d from v refuses after d * tau. Interactions
with a revoked gate are refused and extract nothing. Realised extraction = x * accepted.

Closed form (the paper's Q4 bound, with lambda in place of beta): expected accepted interactions 1/p + lambda tau,
burn pays iff x(1/p + lambda tau) > C. It assumes every gate is revoked tau after detection.
On 1-hop gates the simulation has the same mechanism, so it checks the harness. On 2-hop gates
part of the gates learn after 2 tau, so the simulation exceeds the closed form for tau > 0.
Disagreements are reported and labelled.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np

from rep_graphs import synthetic_tables
from rep_graphs.experiment import ladder_usd, save_results

HERE = Path(__file__).resolve().parent
P_GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
TAU_GRID = [0, 1, 5, 20, 100]
X_GRID = [1, 2, 5, 10, 20, 50, 100, 200, 500]
LAM = 1.0
N_BURNERS = 2000


def gate_sets(n_burners, rng):
    nodes, edges, _ = synthetic_tables()
    G = nx.Graph(); G.add_nodes_from(nodes["node_id"]); G.add_edges_from(edges[["src", "dst"]].to_numpy().tolist())
    cand = [v for v in G if G.degree(v) > 0]
    out = {"1-hop": [], "2-hop": []}
    for v in rng.choice(cand, n_burners, replace=True):
        dist = nx.single_source_shortest_path_length(G, v, cutoff=2)
        out["1-hop"].append(np.array([d for u, d in dist.items() if d == 1]))
        out["2-hop"].append(np.array([d for u, d in dist.items() if d >= 1]))
    return out


def accepted(p, tau, gates, rng):
    """Accepted interactions per burner (Monte Carlo)."""
    pre = rng.geometric(p, size=len(gates)).astype(float)
    post = np.zeros(len(gates))
    if tau > 0:
        for i, d in enumerate(gates):
            horizon = tau * d.max()
            k = rng.poisson(LAM * horizon)
            if k:
                t = rng.random(k) * horizon
                g = d[rng.integers(len(d), size=k)]
                post[i] = np.sum(t < tau * g)
    return pre + post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    C = ladder_usd("travel")[2]
    rows = []
    mean_hops = {}
    for seed in range(args.seeds):
        rng = np.random.default_rng(900 + seed)
        gs = gate_sets(N_BURNERS // args.seeds if args.seeds > 1 else N_BURNERS, rng)
        for mode, gates in gs.items():
            mean_hops.setdefault(mode, []).extend(float(d.mean()) for d in gates)
            for p in P_GRID:
                for tau in TAU_GRID:
                    a = accepted(p, tau, gates, rng)
                    rows.append((mode, p, tau, a))
    cells = []
    for mode in ("1-hop", "2-hop"):
        for p in P_GRID:
            for tau in TAU_GRID:
                a = np.concatenate([r[3] for r in rows if r[0] == mode and r[1] == p and r[2] == tau])
                e_sim, e_cf = float(a.mean()), 1 / p + LAM * tau
                x_sim, x_cf = C / e_sim, C / e_cf
                for x in X_GRID:
                    ratio_sim, ratio_cf = x * e_sim / C, x * e_cf / C
                    cells.append({
                        "gates": mode, "p": p, "tau": tau, "x": x,
                        "realised_over_C": round(ratio_sim, 4),
                        "closed_form_over_C": round(ratio_cf, 4),
                        "share_of_burns_that_pay": round(float(np.mean(x * a > C)), 4),
                        "disagree": bool((ratio_sim > 1) != (ratio_cf > 1)),
                        # both within 5% of C: a sign flip there is Monte Carlo noise (about 3%)
                        "disagree_kind": None if (ratio_sim > 1) == (ratio_cf > 1) else
                        ("on_boundary" if max(abs(ratio_cf - 1), abs(ratio_sim - 1)) <= 0.05 else "off_boundary"),
                    })
                cells.append({"gates": mode, "p": p, "tau": tau, "boundary": True,
                              "accepted_mean_sim": round(e_sim, 3), "accepted_closed_form": round(e_cf, 3),
                              "x_star_sim": round(x_sim, 3), "x_star_closed_form": round(x_cf, 3),
                              "rel_gap": round(e_sim / e_cf - 1, 4)})
    bnd = [c for c in cells if c.get("boundary")]
    grid = [c for c in cells if not c.get("boundary")]
    dis = [c for c in grid if c["disagree"]]
    summ = {}
    for mode in ("1-hop", "2-hop"):
        b = [c for c in bnd if c["gates"] == mode]
        summ[mode] = {"mean_hop_distance_of_gates": round(float(np.mean(mean_hops[mode])), 3),
                      "max_abs_rel_gap": round(max(abs(c["rel_gap"]) for c in b), 4),
                      "max_rel_gap_tau0": round(max(abs(c["rel_gap"]) for c in b if c["tau"] == 0), 4),
                      "grid_cells_disagreeing_on_sign": sum(c["gates"] == mode for c in dis),
                      "of_which_off_boundary": sum(c["gates"] == mode and c["disagree_kind"] == "off_boundary" for c in dis),
                      "grid_cells": sum(c["gates"] == mode for c in grid)}
    print(f"C = ${C:,}, lambda = {LAM}, burners = {N_BURNERS} (SYNTHETIC)")
    for mode, s in summ.items():
        print(mode, s)
    for c in bnd:
        print(f"  {c['gates']} p={c['p']:<5} tau={c['tau']:<4} E[accepted] sim {c['accepted_mean_sim']:>8.2f}  closed {c['accepted_closed_form']:>8.2f}  gap {c['rel_gap']:+.3f}")
    print("sign disagreements (gates, p, tau, x, kind, sim/C, closed/C):")
    for c in dis:
        print("  ", c["gates"], c["p"], c["tau"], c["x"], c["disagree_kind"], c["realised_over_C"], c["closed_form_over_C"])
    out = {"status": "synthetic, untested on real data",
           "setup": {"C_usd": C, "lambda": LAM, "p_grid": P_GRID, "tau_grid": TAU_GRID, "x_grid": X_GRID,
                     "burners": N_BURNERS, "seeds": args.seeds},
           "summary": summ, "boundary": bnd, "grid": grid}
    path = HERE / "burn_results.json"
    import json
    path.write_text(json.dumps({"label": "SYNTHETIC; harness check, untested on real data", **out}, indent=2) + "\n")
    plot(bnd, grid, C)


def plot(bnd, grid, C):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    taus = [0, 5, 100]
    fig, ax = plt.subplots(1, len(taus), figsize=(15, 4.4), sharey=True)
    for a, tau in zip(ax, taus):
        Z = np.array([[next(c["realised_over_C"] for c in grid if c["gates"] == "2-hop" and c["p"] == p and c["tau"] == tau and c["x"] == x)
                       for p in P_GRID] for x in X_GRID])
        im = a.pcolormesh(np.arange(len(P_GRID) + 1), np.arange(len(X_GRID) + 1), np.log10(Z), cmap="RdBu_r",
                          norm=TwoSlopeNorm(0, -3, 3), shading="flat")
        lx = lambda xv: np.interp(np.log10(xv), np.log10(X_GRID), np.arange(len(X_GRID))) + 0.5
        cx = np.arange(len(P_GRID)) + 0.5
        for mode, ls, lab in (("closed", "-", "closed form x(1/p + lambda tau) = C"), ("2-hop", "--", "simulation, 2-hop gates"),
                              ("1-hop", ":", "simulation, 1-hop gates")):
            key = "x_star_closed_form" if mode == "closed" else "x_star_sim"
            gm = "2-hop" if mode == "closed" else mode
            ys = [next(c[key] for c in bnd if c["gates"] == gm and c["p"] == p and c["tau"] == tau) for p in P_GRID]
            a.plot(cx, lx(np.clip(ys, X_GRID[0], X_GRID[-1])), ls, color="k", lw=1.5, label=lab)
        for c in grid:
            if c["gates"] == "2-hop" and c["tau"] == tau and c["disagree_kind"] == "off_boundary":
                a.text(P_GRID.index(c["p"]) + 0.5, X_GRID.index(c["x"]) + 0.5, "disagrees", ha="center", va="center", fontsize=7)
            elif c["gates"] == "2-hop" and c["tau"] == tau and c["disagree_kind"] == "on_boundary":
                a.text(P_GRID.index(c["p"]) + 0.5, X_GRID.index(c["x"]) + 0.5, "tie", ha="center", va="center", fontsize=7, color="#5f6368")
        a.set_xticks(cx, [str(p) for p in P_GRID]); a.set_yticks(np.arange(len(X_GRID)) + 0.5, [f"${x}" for x in X_GRID])
        a.set_xlabel("p, detection probability per interaction"); a.set_title(f"tau = {tau}")
    ax[0].set_ylabel("x, value extracted per interaction")
    ax[0].legend(fontsize=7, loc="upper right", frameon=True)
    fig.colorbar(im, ax=ax, label="log10(realised extraction / acquisition cost), 2-hop gates", shrink=0.85)
    fig.suptitle(f"acquire-versus-burn boundary (C = ${C:,}, lambda = 1)")
    fig.text(0.99, 0.01, "SYNTHETIC", ha="right", va="bottom", fontsize=8, color="#5f6368")
    fig.savefig(HERE / "burn_boundary.png", dpi=120, facecolor="white", bbox_inches="tight")


if __name__ == "__main__":
    main()
