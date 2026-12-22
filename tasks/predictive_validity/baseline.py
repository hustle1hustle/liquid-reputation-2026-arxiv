"""Q2, predictive validity on the SYNTHETIC graph.

Part A (leakage check, one line in the README). Hide 15% of endorsement edges, score held-out
positives against sampled non-edges with common neighbours, Adamic-Adar, preferential attachment
and a logistic regression on attested-tier pair features. The generator draws endorsement
endpoints almost uniformly, so every scorer should sit at chance.

Part B (the measured object). Predict whether two users share a chat room. Rooms are
archetype-biased in the generator, and the generator's tiers are drawn from the archetype,
so at sigma = 0 this is circular. Knobs as in Q3 (rep_graphs.experiment): sigma = noise on the
attested signal, rho = share of users who inflate every self-declared tier to the maximum
(uniform). Scorers:
  common_neighbors, adamic_adar, pref_attachment, topology_logreg   (endorse + invite graph)
  profile_logreg     taste cosine + same city (non-tier attributes)
  declared_logreg    self-declared tier pair features + profile
  verified_logreg    attested tier pair features + profile
Reported: lift = AUC(verified_logreg) - max AUC over the simple baselines (all scorers above
except verified), per seed, then mean and 95% t-interval over 10 seeds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from rep_graphs import TIER_COLS, synthetic_tables
from rep_graphs.experiment import ci95, declared_tiers, noisy_tiers, save_results

HERE = Path(__file__).resolve().parent
HOLDOUT = 0.15
N_POS_B = 6000
SIGMAS = [0.0, 0.5, 1.0, 2.0]
RHOS = [0.0, 0.1, 0.3, 0.5]
DEFAULT_SIGMA, DEFAULT_RHO = 1.0, 0.1
BASELINES = ["common_neighbors", "adamic_adar", "pref_attachment", "topology_logreg",
             "profile_logreg", "declared_logreg"]


def topo_scores(G, pairs):
    cn = [len(list(nx.common_neighbors(G, a, b))) for a, b in pairs]
    aa = [s for _, _, s in nx.adamic_adar_index(G, pairs)]
    pa = [s for _, _, s in nx.preferential_attachment(G, pairs)]
    return np.column_stack([cn, aa, pa]).astype(float)


def tier_feats(T, a, b):
    ta, tb = T[a], T[b]
    return np.column_stack([np.abs(ta - tb), ta.sum(1), tb.sum(1), ta.max(1), tb.max(1)])


def profile_feats(nodes, a, b):
    taste = nodes[[c for c in nodes.columns if c.startswith("taste_")]].to_numpy(float)
    taste = taste / (np.linalg.norm(taste, axis=1, keepdims=True) + 1e-9)
    city = nodes["city"].to_numpy()
    return np.column_stack([(taste[a] * taste[b]).sum(1), (city[a] == city[b]).astype(float)])


def fit_auc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    return float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1]))


def sample_neg(rng, n, known, k):
    out = set()
    while len(out) < k:
        a, b = rng.choice(n, 2, replace=False)
        key = (min(a, b), max(a, b))
        if key not in known:
            out.add(key)
    return list(out)


def part_a(nodes, edges, seed):
    rng = np.random.default_rng(seed)
    n = len(nodes)
    endorse = {(min(a, b), max(a, b)) for a, b in edges[edges.type == "endorse"][["src", "dst"]].to_numpy()}
    invite = {(min(a, b), max(a, b)) for a, b in edges[edges.type == "invite"][["src", "dst"]].to_numpy()}
    endorse = sorted(endorse - invite)
    rng.shuffle(endorse)
    nt = int(HOLDOUT * len(endorse))
    test_pos, val_pos, fit_pos = endorse[:nt], endorse[nt:2 * nt], endorse[2 * nt:]
    known = set(endorse) | invite
    test_neg = sample_neg(rng, n, known, nt)
    val_neg = sample_neg(rng, n, known | set(test_neg), nt)
    Gt = nx.Graph(); Gt.add_nodes_from(range(n)); Gt.add_edges_from(invite); Gt.add_edges_from(endorse[nt:])
    Gv = nx.Graph(); Gv.add_nodes_from(range(n)); Gv.add_edges_from(invite); Gv.add_edges_from(fit_pos)
    yt = np.r_[np.ones(nt), np.zeros(nt)]
    pt, pv = test_pos + test_neg, val_pos + val_neg
    St = topo_scores(Gt, pt)
    T = nodes[TIER_COLS].to_numpy(float)
    at, bt = np.array(pt).T; av, bv = np.array(pv).T
    res = {nm: float(roc_auc_score(yt, St[:, j])) for j, nm in enumerate(["common_neighbors", "adamic_adar", "pref_attachment"])}
    res["verified_logreg"] = fit_auc(tier_feats(T, av, bv), yt, tier_feats(T, at, bt), yt)
    return res


def part_b_pairs(nodes, edges, mem, seed):
    rng = np.random.default_rng(seed)
    n = len(nodes)
    rooms = mem.groupby("node_id")["room_id"].apply(set).to_dict()
    by_room = [r for r in mem.groupby("room_id")["node_id"].apply(list) if len(r) >= 2]
    pos = set()
    while len(pos) < N_POS_B:
        r = by_room[rng.integers(len(by_room))]
        a, b = rng.choice(r, 2, replace=False)
        pos.add((min(a, b), max(a, b)))
    neg = set()
    while len(neg) < len(pos):
        a, b = rng.choice(n, 2, replace=False)
        if not (rooms.get(a, set()) & rooms.get(b, set())):
            neg.add((min(a, b), max(a, b)))
    pairs = np.array(sorted(pos) + sorted(neg))
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    perm = rng.permutation(len(pairs))
    return pairs, y, perm[: len(pairs) // 2], perm[len(pairs) // 2:]


def part_b(nodes, G, pairs, y, tr, te, topo, prof, sigma, rho, seed):
    rng = np.random.default_rng(seed + 17)
    a, b = pairs[:, 0], pairs[:, 1]
    V = noisy_tiers(nodes, sigma, rng).to_numpy(float)
    D, _ = declared_tiers(nodes, sigma, rho, rng)
    D = D.to_numpy(float)
    res = {nm: float(roc_auc_score(y[te], topo[te, j])) for j, nm in enumerate(["common_neighbors", "adamic_adar", "pref_attachment"])}
    fit = lambda X: fit_auc(X[tr], y[tr], X[te], y[te])
    res["topology_logreg"] = fit(topo)
    res["profile_logreg"] = fit(prof)
    res["declared_logreg"] = fit(np.c_[tier_feats(D, a, b), prof])
    res["verified_logreg"] = fit(np.c_[tier_feats(V, a, b), prof])
    best = max(BASELINES, key=lambda k: res[k])
    res["best_baseline"] = best
    res["lift_verified_over_best"] = res["verified_logreg"] - res[best]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    nodes, edges, mem = synthetic_tables()
    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    n = len(nodes)
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(edges[["src", "dst"]].to_numpy().tolist())

    a_runs = [part_a(nodes, edges, 11 + s) for s in range(args.seeds)]
    a_all = [v for r in a_runs for v in r.values()]
    part_a_summary = {k: ci95([r[k] for r in a_runs]) for k in a_runs[0]}
    part_a_summary["range_all_scorers_all_seeds"] = [round(min(a_all), 4), round(max(a_all), 4)]
    print(f"A) leakage check: AUC range over scorers and seeds {part_a_summary['range_all_scorers_all_seeds']}")

    seeds_data = []
    for s in range(args.seeds):
        pairs, y, tr, te = part_b_pairs(nodes, edges, mem, 500 + s)
        seeds_data.append((pairs, y, tr, te, topo_scores(G, [tuple(p) for p in pairs]),
                           profile_feats(nodes, pairs[:, 0], pairs[:, 1])))
    grid = {}
    for sigma in SIGMAS:
        for rho in RHOS:
            runs = [part_b(nodes, G, *sd, sigma, rho, 500 + s) for s, sd in enumerate(seeds_data)]
            keys = BASELINES + ["verified_logreg", "lift_verified_over_best"]
            cell = {k: ci95([r[k] for r in runs]) for k in keys}
            cell["best_baseline_counts"] = {k: sum(r["best_baseline"] == k for r in runs) for k in BASELINES if any(r["best_baseline"] == k for r in runs)}
            grid[f"sigma={sigma},rho={rho}"] = cell
    print("B) shared-room AUC, lift of verified over best simple baseline (mean [95% CI]):")
    for key, c in grid.items():
        l = c["lift_verified_over_best"]
        print(f"  {key:<18} verified {c['verified_logreg']['mean']:.3f}  declared {c['declared_logreg']['mean']:.3f}  "
              f"profile {c['profile_logreg']['mean']:.3f}  topo {c['topology_logreg']['mean']:.3f}  "
              f"lift {l['mean']:+.3f} [{l['lo']:+.3f},{l['hi']:+.3f}]  best {c['best_baseline_counts']}")
    save_results(HERE, {
        "status": "synthetic, untested on real data",
        "setup": {"holdout_fraction_A": HOLDOUT, "positives_B": N_POS_B, "sigmas": SIGMAS, "rhos": RHOS,
                  "seeds": args.seeds, "default": {"sigma": DEFAULT_SIGMA, "rho": DEFAULT_RHO},
                  "misreporting": "uniform", "simple_baselines": BASELINES,
                  "oracle_note": "sigma=0 tiers are drawn from the latent archetype that also biases rooms; circular by construction"},
        "part_A_leakage_check": part_a_summary,
        "part_B_shared_room": grid,
    })
    plot(grid)


def plot(grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, xs, keyf, xl in ((ax[0], SIGMAS, lambda v: f"sigma={v},rho={DEFAULT_RHO}", f"sigma (rho = {DEFAULT_RHO})"),
                            (ax[1], RHOS, lambda v: f"sigma={DEFAULT_SIGMA},rho={v}", f"rho (sigma = {DEFAULT_SIGMA})")):
        ys = [grid[keyf(v)]["lift_verified_over_best"] for v in xs]
        a.plot(xs, [y["mean"] for y in ys], "o-", color="#3B5BFF")
        a.fill_between(xs, [y["lo"] for y in ys], [y["hi"] for y in ys], color="#3B5BFF", alpha=0.15)
        a.axhline(0, color="k", lw=0.5); a.set_xlabel(xl); a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("AUC lift of verified over best simple baseline")
    ax[0].plot([0], [grid[f"sigma=0.0,rho={DEFAULT_RHO}"]["lift_verified_over_best"]["mean"]], "o", mfc="white", color="#3B5BFF")
    ax[0].annotate("sigma = 0: oracle, circular", (0, grid[f"sigma=0.0,rho={DEFAULT_RHO}"]["lift_verified_over_best"]["mean"]),
                   xytext=(8, -4), textcoords="offset points", fontsize=8, color="#3B5BFF")
    fig.text(0.995, 0.01, "SYNTHETIC", ha="right", va="bottom", fontsize=8, color="#5f6368")
    fig.tight_layout(); fig.savefig(HERE / "lift.png", dpi=120, facecolor="white")


if __name__ == "__main__":
    main()
