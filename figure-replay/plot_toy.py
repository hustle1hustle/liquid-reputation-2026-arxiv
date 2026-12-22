"""Plot the paper figures from local aggregate inputs. See README.md for coverage.
Adapted from REP joint/fig_toy_two_panel.py and REP Bench kdistinct/make_outputs.py. Changes include reduced inputs and plots only.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent

def read(name):
    return json.loads((HERE / name).read_text())

S = read("toy.json")
TAUS = (0, 2, 10)
col = {0: "#1f77b4", 2: "#ff7f0e", 10: "#2ca02c"}
pcol = {"P1": "#1f77b4", "PM": "#d62728", "A5": "#9467bd", "Aexh": "#2ca02c"}
fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
for c in S["cells"]:
    if "P1" in c:
        m, lo, hi = c["P1"]["frauds"]
        ax[0].errorbar(c["P1"]["bound"], m, yerr=[[m - lo], [hi - m]], fmt="o" if c["P1"]["censored"] == 0 else "x",
                       ms=3, color=col[c["tau"]], alpha=0.7)
    for pl, mk in (("P1", "o"), ("PM", "s"), ("A5", "^"), ("Aexh", "D")):
        if pl in c:
            ax[1].plot(c["xS"], c[pl]["breakeven"][0], mk, ms=3, color=pcol[pl], alpha=0.6)
for a in ax:
    hi = max(a.get_xlim()[1], a.get_ylim()[1])
    a.plot([1e-3, hi * 2], [1e-3, hi * 2], "k--", lw=0.8)
ax[0].set_xscale("log"); ax[0].set_yscale("log")
ax[0].set_xlabel(r"calibrated $M\bar s(1-p)^{-\bar s}$"); ax[0].set_ylabel("simulated total frauds")
ax[0].set_title("one-identity revocation: total frauds (x = still active)", fontsize=9)
ax[0].legend([Line2D([], [], color=col[t], marker="o", ls="") for t in TAUS], [rf"$\tau$={t}" for t in TAUS], fontsize=7)
ax[1].set_xlabel(r"$x\bar s$"); ax[1].set_ylabel("simulated break-even price")
ax[1].set_title("break-even price by plan", fontsize=9)
ax[1].legend([Line2D([], [], color=pcol[k], marker=m, ls="") for k, m in (("P1", "o"), ("PM", "s"), ("A5", "^"), ("Aexh", "D"))],
             ["passive, reach 1", "passive, reach M", "abandon after 5", "exhaust"], fontsize=7)
fig.suptitle("Synthetic toy sweep: calibrated against simulated", fontsize=10)
fig.tight_layout()
fig.savefig("fig_toy.pdf", metadata={"CreationDate": None})
plt.close(fig)

points = read("kdistinct.json")
L = ["ETC", "UCB", "UCB_hold", "design"]; NAME = {"ETC": "explore-then-commit", "UCB": "UCB", "UCB_hold": "UCB, hold then fill", "design": "designed windows"}
PRIOR_TOP = 0.44889715225004484  # Dashed prior RMSE reference, averaged across 20 seeds.
MK = {"ETC": "s", "UCB": "o", "UCB_hold": "^", "design": "D"}; FC = {"ETC": "white", "UCB": "0.6", "UCB_hold": "white", "design": "black"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, fam in zip(ax, ("overlap", "partition")):
    for l in L:
        xs, ys = [], []
        for kd, m, x, y in points[fam][l]:
            xs.append(x)
            ys.append(y)
            a.annotate(f"{kd},{m}", (x, y), textcoords="offset points", xytext=(4, 3), fontsize=6)
        a.scatter(xs, ys, marker=MK[l], facecolors=FC[l], edgecolors="black", s=34, linewidths=0.8, label=NAME[l], zorder=3)
    a.axhline(points[fam]["UCB"][0][3], color="0.5", lw=0.7, ls=":"); a.axvline(PRIOR_TOP, color="0.5", lw=0.7, ls="--")
    a.set_yscale("log"); a.set_xscale("log"); a.set_xlim(0.004, 0.6); a.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.45]); a.set_xticklabels(["0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.45"]); a.minorticks_off(); a.set_yticks([2000, 3000, 5000, 10000, 20000, 50000]); a.set_yticklabels(["2,000", "3,000", "5,000", "10,000", "20,000", "50,000"]); a.set_xlabel("release-only third party, RMSE on the top 10% of agents"); a.set_title(f"{fam} family", fontsize=10)
ax[0].set_ylabel("regret at $T = 10^5$"); ax[0].legend(fontsize=7, loc="upper left", frameon=False)
fig.text(0.5, 0.005, "Labels: $k_d$, $m$. Dotted: UCB with individual feedback ($k_d = 1$, $m = 1$). Dashed: error of the prior mean on the top 10%. SYNTHETIC, $N = 100$, $k = 5$, $D = 0$, 20 seeds.", ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("s9_kdistinct.pdf", metadata={"CreationDate": None})
plt.close(fig)
