"""A5r figure: profit per round of the repeated attack by variant and revocation delay, x = 10, p = 0.1.
SIMULATION SEEDED BY REAL DATA. Greyscale-safe, no title. Usage: python -B figs_reentry.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "hatch.linewidth": 0.5})
res = json.load(open(os.path.join(HERE, "results_reentry.json")))
C = res["cells"]; TAU = res["grids"]["tau"]; X, P = "10", 0.1


def get(key, tau, hz, c="0"):
    k = key.replace("TAU", str(tau)).replace("PP", str(P))
    if k not in C or hz not in C[k]:
        return None
    return C[k][hz]["profit_per_round"][X][c]


LEFT = [("ring-wide revocation, free identities", "free_ring|p=PP|tau=TAU", "0", "0.15", ""),
        ("member-only revocation, free identities\n(= nullifier, persons unlimited and free)", "null_a|P=unl|p=PP|tau=TAU", "0", "0.45", ""),
        ("nullifier, mark (a), unlimited, $c_{person}=100$", "null_a|P=unl|p=PP|tau=TAU", "100", "0.7", "///"),
        ("nullifier, mark (b), unlimited, $c_{person}=0$", "null_b|P=unl|p=PP|tau=TAU", "0", "0.9", ""),
        ("nullifier, mark (b), unlimited, $c_{person}=10$", "null_b|P=unl|p=PP|tau=TAU", "10", "1.0", "xxx")]
RIGHT = [("mark (a), $P=50$", "null_a|P=50|p=PP|tau=TAU", "0", "0.15", ""),
         ("mark (a), $P=20$", "null_a|P=20|p=PP|tau=TAU", "0", "0.45", ""),
         ("mark (a), $P=10$ (hub rotation)", "null_a|P=10|p=PP|tau=TAU", "0", "0.7", ""),
         ("mark (a), $P=10$, re-planning", "null_a|P=10|p=PP|tau=TAU|replan", "0", "0.7", "///"),
         ("mark (b), $P=50$", "null_b|P=50|p=PP|tau=TAU", "0", "0.9", ""),
         ("mark (b), $P=10$", "null_b|P=10|p=PP|tau=TAU", "0", "1.0", ""),
         ("mark (b), $P=10$, re-planning", "null_b|P=10|p=PP|tau=TAU|replan", "0", "1.0", "xxx")]

fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3), sharey=True)
for ax, rows, hz, lab in ((axs[0], LEFT, "h40", "first 40 rounds"), (axs[1], RIGHT, "h120", "120 rounds, $c_{person}=0$")):
    rows = [r for r in rows if get(r[1], TAU[0], hz, r[2]) is not None]
    w = 0.8 / len(rows)
    for i, (name, key, c, col, hatch) in enumerate(rows):
        v = [get(key, t, hz, c) for t in TAU]
        m = np.array([a["mean"] for a in v]); lo = np.array([a["lo"] for a in v]); hi = np.array([a["hi"] for a in v])
        xs = np.arange(len(TAU)) - 0.4 + (i + 0.5) * w
        ax.bar(xs, m, w * 0.92, color=col, edgecolor="black", linewidth=0.5, hatch=hatch, label=name)
        ax.errorbar(xs, m, yerr=[m - lo, hi - m], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.2)
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xticks(range(len(TAU))); ax.set_xticklabels([f"$\\tau={t}$" for t in TAU])
    ax.set_xlabel(f"revocation delay ({lab})")
    ax.legend(fontsize=5.6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1 if ax is axs[0] else 2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axs[0].set_ylabel("profit per round, $x=10$, $p=0.1$")
fig.subplots_adjust(left=0.08, right=0.99, top=0.97, bottom=0.44, wspace=0.06)
fig.savefig(os.path.join(FIG, "reentry_profit_x10.pdf")); fig.savefig(os.path.join(FIG, "reentry_profit_x10.png"), dpi=170)
print("figure written")
