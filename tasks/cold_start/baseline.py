"""Q3, cold start: rank newcomers for an intent before they have a graph footprint.

SYNTHETIC. Newcomers = the last 10% of accounts by join order. Their incoming endorsements are
hidden (they just arrived), so the observed graph only has their invite edge and what they gave.

Ground truth. The generator's tiers are drawn from a latent archetype, so a label that is the
archetype itself would make the attested ranker an oracle at sigma = 0. Relevance therefore has a
component the tiers cannot see: for each account and intent, with probability SIGNAL_SHARE (0.6)
relevance follows the archetype, and otherwise it is an independent coin with the same overall
rate (drawn once, fixed seed, independent of every ranker's inputs).
  ai_power     archetype part: archetype in {power-user, builder}
  luxury_trip  archetype part: archetype in {luxury, nomad}

Circularity knobs (rep_graphs.experiment):
  sigma          noise on the attested signal: tier = clip(round(tier_gen + N(0, sigma^2))).
                 sigma = 0 is the generator's tier; with the independent label component it
                 is the best tier-based ranker, not an oracle.
  rho            share of users who inflate every self-declared tier to the maximum. The declared
                 signal is an independent noisy proxy at the same sigma before misreporting.
                 Misreporters are uniform by default.
  newcomer_skew  separate panel, off by default: a newcomer is s times as likely to misreport.

Rankers, all with the same intent weights (ai_power: 2*ai + travel; luxury_trip: 2*travel + mobility):
  degree, pagerank   observed graph, not intent-aware
  verified           intent score on attested tiers
  declared           intent score on self-declared tiers
  declared_graph     z(declared score) + z(log pagerank)
Metric: precision@k (k = 10, 50, 100), newcomers and established, and the newcomer minus
established gap. 10 seeds, mean and 95% t-interval.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import numpy as np

from rep_graphs import synthetic_tables
from rep_graphs.experiment import ci95, declared_tiers, noisy_tiers, save_results

HERE = Path(__file__).resolve().parent
SIGNAL_SHARE = 0.6
LABEL_SEED = 0x524550000003
NEW_FRAC = 0.10
KS = [10, 50, 100]
SIGMAS = [0.0, 0.5, 1.0, 2.0]
RHOS = [0.0, 0.1, 0.3, 0.5]
DEFAULT_SIGMA, DEFAULT_RHO = 1.0, 0.1
SKEW = 5.0
INTENTS = {
    "ai_power": ({"power-user", "builder"}, lambda T: 2 * T["ai_tier"] + T["travel_tier"]),
    "luxury_trip": ({"luxury", "nomad"}, lambda T: 2 * T["travel_tier"] + T["mobility_tier"]),
}
RANKERS = ["degree", "pagerank", "verified", "declared", "declared_graph"]


def zs(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-12)


def prec_at(score, rel, k, rng):
    order = np.lexsort((rng.random(len(score)), -np.asarray(score, float)))
    return float(rel[order[:k]].mean())


def setup():
    nodes, edges, _ = synthetic_tables()
    nodes = nodes.sort_values("node_id").reset_index(drop=True)
    cut = nodes["join_order"].quantile(1 - NEW_FRAC)
    newc = (nodes["join_order"] > cut).to_numpy()
    newset = set(nodes.loc[newc, "node_id"])
    hide = (edges["type"] == "endorse") & edges["dst"].isin(newset)
    obs = edges[~hide]
    G = nx.DiGraph(); G.add_nodes_from(nodes["node_id"]); G.add_edges_from(zip(obs["src"], obs["dst"]))
    pr = nx.pagerank(G)
    deg = dict(G.degree())
    ids = nodes["node_id"].to_numpy()
    return nodes, newc, np.array([deg[v] for v in ids], float), np.array([pr[v] for v in ids]), int(hide.sum())


def relevance(nodes, intent, arch):
    """Archetype-driven with probability SIGNAL_SHARE, else an independent coin at the same rate."""
    arch_rel = nodes["latent_archetype"].isin(arch).to_numpy()
    rng = np.random.default_rng([LABEL_SEED, sum(map(ord, intent))])
    follow = rng.random(len(arch_rel)) < SIGNAL_SHARE
    coin = rng.random(len(arch_rel)) < arch_rel.mean()
    return np.where(follow, arch_rel, coin)


def one_run(nodes, newc, deg, pr, sigma, rho, seed, skew=1.0):
    rng = np.random.default_rng(seed)
    ver = noisy_tiers(nodes, sigma, rng)
    dec, _ = declared_tiers(nodes, sigma, rho, rng, newcomer=newc, newcomer_skew=skew)
    out = {}
    for intent, (arch, score) in INTENTS.items():
        rel_all = relevance(nodes, intent, arch)
        sv, sd = score(ver).to_numpy(), score(dec).to_numpy()
        for pool_name, mask in (("newcomers", newc), ("established", ~newc)):
            rel = rel_all[mask]
            sc = {"degree": deg[mask], "pagerank": pr[mask], "verified": sv[mask], "declared": sd[mask],
                  "declared_graph": zs(sd[mask]) + zs(np.log(pr[mask]))}
            for r in RANKERS:
                for k in KS:
                    out[(pool_name, intent, r, k)] = prec_at(sc[r], rel, k, rng)
            out[(pool_name, intent, "base_rate", 0)] = float(rel.mean())
    return out


def summarise(runs):
    keys = runs[0].keys()
    res = {}
    for key in keys:
        pool, intent, r, k = key
        res.setdefault(f"{pool}/{intent}", {})[r if r == "base_rate" else f"{r}_p@{k}"] = ci95([x[key] for x in runs])
    for intent in INTENTS:
        for r in RANKERS:
            gaps = [x[("newcomers", intent, r, 50)] - x[("established", intent, r, 50)] for x in runs]
            res.setdefault(f"gap_newcomer_minus_established/{intent}", {})[f"{r}_p@50"] = ci95(gaps)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--newcomer-skew", type=float, default=1.0,
                    help="misreporting skew toward newcomers for the main grid (default 1 = uniform)")
    args = ap.parse_args()
    nodes, newc, deg, pr, hidden = setup()
    grid = {}
    for sigma in SIGMAS:
        for rho in RHOS:
            runs = [one_run(nodes, newc, deg, pr, sigma, rho, 100 * s + 7, args.newcomer_skew) for s in range(args.seeds)]
            grid[f"sigma={sigma},rho={rho}"] = summarise(runs)
    skew_panel = {}
    for rho in RHOS:
        runs = [one_run(nodes, newc, deg, pr, DEFAULT_SIGMA, rho, 100 * s + 7, SKEW) for s in range(args.seeds)]
        skew_panel[f"sigma={DEFAULT_SIGMA},rho={rho}"] = summarise(runs)

    d = grid[f"sigma={DEFAULT_SIGMA},rho={DEFAULT_RHO}"]
    print(f"newcomers: {int(newc.sum())}, hidden incoming endorsements: {hidden} (SYNTHETIC)")
    print(f"p@50 at sigma={DEFAULT_SIGMA}, rho={DEFAULT_RHO} (mean [95% CI]):")
    for key, row in d.items():
        if key.startswith("gap"):
            continue
        print(f"  {key:<26} base {row['base_rate']['mean']:.3f}  " + "  ".join(
            f"{r} {row[f'{r}_p@50']['mean']:.3f} [{row[f'{r}_p@50']['lo']:.3f},{row[f'{r}_p@50']['hi']:.3f}]" for r in RANKERS))
    print("best tier ranker (sigma=0, rho=0) verified p@50, newcomers/ai_power:",
          grid["sigma=0.0,rho=0.0"]["newcomers/ai_power"]["verified_p@50"]["mean"])
    save_results(HERE, {
        "status": "synthetic, untested on real data",
        "setup": {"newcomer_fraction": NEW_FRAC, "hidden_incoming_endorsements": hidden,
                  "newcomers": int(newc.sum()), "sigmas": SIGMAS, "rhos": RHOS, "seeds": args.seeds,
                  "default": {"sigma": DEFAULT_SIGMA, "rho": DEFAULT_RHO},
                  "misreporting": "uniform" if args.newcomer_skew == 1.0 else f"newcomer_skew={args.newcomer_skew}",
                  "sigma0_note": "sigma=0 tiers are the generator tiers; relevance has an independent component (signal_share), so this is the best tier-based ranker, not an oracle", "signal_share": SIGNAL_SHARE},
        "grid": grid,
        "newcomer_skew_panel": {"skew": SKEW, "sigma": DEFAULT_SIGMA, "by_rho": skew_panel},
    })
    plot(grid, skew_panel)


def plot(grid, skew_panel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"degree": "#9aa0a6", "pagerank": "#5f6368", "verified": "#3B5BFF", "declared": "#e8710a",
           "declared_graph": "#b06000"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    key = "newcomers/ai_power"
    for r in RANKERS:
        # the attested signal at sigma = 0: the best tier-based ranker, drawn as the dashed reference line
        xs = [s for s in SIGMAS if not (r == "verified" and s == 0)]
        ys = [grid[f"sigma={s},rho={DEFAULT_RHO}"][key][f"{r}_p@50"] for s in xs]
        ax[0].plot(xs, [y["mean"] for y in ys], "o-", color=col[r], label=r)
        ax[0].fill_between(xs, [y["lo"] for y in ys], [y["hi"] for y in ys], color=col[r], alpha=0.15)
        ys = [grid[f"sigma={DEFAULT_SIGMA},rho={p}"][key][f"{r}_p@50"] for p in RHOS]
        ax[1].plot(RHOS, [y["mean"] for y in ys], "o-", color=col[r], label=r)
        ax[1].fill_between(RHOS, [y["lo"] for y in ys], [y["hi"] for y in ys], color=col[r], alpha=0.15)
    oracle = grid["sigma=0.0,rho=0.0"][key]["verified_p@50"]["mean"]
    for a in ax[:2]:
        a.axhline(oracle, ls="--", color="#3B5BFF", lw=1)
        a.text(a.get_xlim()[1], oracle, " sigma = 0 (best tier ranker)", va="center", ha="left", fontsize=8, color="#3B5BFF")
    base = grid[f"sigma={DEFAULT_SIGMA},rho={DEFAULT_RHO}"][key]["base_rate"]["mean"]
    ax[0].set_xlabel("sigma (noise on the attested signal)"); ax[0].set_title(f"p@50 vs sigma (rho = {DEFAULT_RHO})")
    ax[1].set_xlabel("rho (share misreporting, uniform)"); ax[1].set_title(f"p@50 vs rho (sigma = {DEFAULT_SIGMA})")
    for r in ("verified", "declared"):
        for skew_on, ls in ((False, "-"), (True, ":")):
            src = skew_panel if skew_on else {f"sigma={DEFAULT_SIGMA},rho={p}": grid[f"sigma={DEFAULT_SIGMA},rho={p}"] for p in RHOS}
            ys = [src[f"sigma={DEFAULT_SIGMA},rho={p}"]["gap_newcomer_minus_established/ai_power"][f"{r}_p@50"]["mean"] for p in RHOS]
            ax[2].plot(RHOS, ys, "o" + ls, color=col[r], label=f"{r}, {'newcomer skew x%g' % SKEW if skew_on else 'uniform'}")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_xlabel("rho"); ax[2].set_title(f"newcomer minus established p@50\n(newcomer_skew panel, sigma = {DEFAULT_SIGMA})", fontsize=10)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    ax[0].axhline(base, color="k", lw=0.5, ls=":"); ax[0].set_ylabel("precision@50, newcomers, ai_power")
    ax[0].legend(fontsize=8, frameon=False); ax[2].legend(fontsize=7, frameon=False)
    fig.text(0.995, 0.01, "SYNTHETIC", ha="right", va="bottom", fontsize=8, color="#5f6368")
    fig.tight_layout(); fig.savefig(HERE / "sigma_rho.png", dpi=120, facecolor="white")


if __name__ == "__main__":
    main()
