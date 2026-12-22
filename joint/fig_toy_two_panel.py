"""Toy-sweep figure, two panels. The per-round rate panel was withdrawn with the rate claim.

    python -B fig_toy_two_panel.py SUMMARY_TOY_JSON OUT_PDF

Reads the stored summary of the synthetic sweep (no simulation). s_bar is the mean number of selections of an
unrevoked identity within the 1,000-round horizon (calibration plan, p = 0): a finite-horizon mean, not a bound.
"""
import sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = json.load(open(sys.argv[1]))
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
fig.savefig(sys.argv[2])
