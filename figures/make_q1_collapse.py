"""Q1 comparison: minimum spend to reach the top 1% against attack edges g (SYNTHETIC).

Reads tasks/manipulation_cost/results.json and writes figures/q1_collapse.png and .pdf. Two
panels, one per attack-edge endpoint rule (edges onto sybils, edges onto the target). Lines:
median over (target, seed) pairs; bands: IQR. A spend of $0 sits on the bottom "$0" row.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "tasks" / "manipulation_cost" / "results.json"
FREE_Y = 10.0
LINES = [("raw_pagerank", "raw PageRank", "#9aa0a6", 1.0),
         ("verified_context", "naive PPR on attested teleport", "#3B5BFF", 1.25),
         ("axiom1_verified", "axiom-faithful, 1-hop", "#0A0A0F", 1.56),
         ("axiom3_verified", "axiom-faithful, capped multi-hop", "#b06000", 1.95)]
TITLES = {"sybil": "attack edges endorse the sybils", "target": "attack edges endorse the target directly"}


def ymap(v, dodge):
    if v is None:
        return np.nan
    return FREE_Y * dodge if v <= 0 else v


def main():
    r = json.loads(RES.read_text())
    gs = r["setup"]["g_grid"]
    x = np.arange(len(gs))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=100, sharey=True)
    fig.patch.set_facecolor("white")
    top = 0
    for ax, ep in zip(axes, r["setup"]["endpoints"]):
        q = r["min_spend_to_top1"][ep]
        ax.axhspan(FREE_Y / 1.6, FREE_Y * 2.6, color="#f1f3f4", zorder=0)
        for key, label, color, dodge in LINES:
            med = np.array([ymap(q[key][str(g)]["median"], dodge) for g in gs])
            lo = np.array([ymap(q[key][str(g)]["q25"], dodge) for g in gs])
            hi = np.array([ymap(q[key][str(g)]["q75"], dodge) for g in gs])
            top = max(top, np.nanmax(hi))
            ax.fill_between(x, lo, hi, color=color, alpha=0.10, lw=0)
            ax.plot(x, med, "o-", color=color, lw=2.4, ms=6, label=label)
        ax.set_yscale("log")
        ax.set_xticks(x, [str(g) for g in gs], fontsize=12)
        ax.set_xlabel("attack edges g", fontsize=13)
        ax.set_title(TITLES[ep], fontsize=13)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylim(FREE_Y / 1.6, top * 3)
    ticks = [FREE_Y] + [t for t in (1e2, 1e3, 1e4, 1e5, 1e6) if t <= top * 3]
    axes[0].set_yticks(ticks, ["$0"] + [f"${t:,.0f}" for t in ticks[1:]], fontsize=12)
    axes[0].minorticks_off()
    axes[0].set_ylabel("minimum spend to reach the top 1%", fontsize=13)
    axes[1].legend(fontsize=11, frameon=False, loc="center right")
    n = r["setup"]["targets_per_seed"] * r["setup"]["seeds"]
    fig.suptitle(f"median and IQR over {n} target and seed pairs; spend is spend_floor_usd, a lower bound on outlay",
                 fontsize=11, color="#5f6368", x=0.01, ha="left")
    fig.text(0.995, 0.01, "SYNTHETIC", ha="right", va="bottom", fontsize=11, color="#5f6368")
    fig.tight_layout()
    fig.savefig(REPO / "figures" / "q1_collapse.png", dpi=100, facecolor="white")
    fig.savefig(REPO / "figures" / "q1_collapse.pdf", facecolor="white", metadata={"CreationDate": None})
    print("wrote figures/q1_collapse.png, figures/q1_collapse.pdf")


if __name__ == "__main__":
    main()
