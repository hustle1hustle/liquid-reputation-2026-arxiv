"""A2 attack profit: figures from results_profit.json (forest: SIMULATION SEEDED BY REAL DATA) and, if
present, results_profit_playground.json (SYNTHETIC). Greyscale-safe, no titles with claims.
Usage: python figs_profit.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})

# display names; the keys are the historical configuration keys and stay unchanged
NAMES = {"conserved": "fanout-normalized\ndelegation", "conserved_clique": "fanout-normalized,\nclique ring", "raw": "raw\nPageRank",
         "tr_fixed": "TrustRank,\nfixed set", "tr_open1": "TrustRank,\nseeds mass$\\geq$1", "tr_open2": "TrustRank,\nseeds mass$\\geq$2",
         "eigentrust": "EigenTrust", "sr_filter": "SybilRank\nfilter", "review_cw1": "review score,\n$c_w=1$",
         "review_cw0.1": "review score,\n$c_w=0.1$", "review_cw10": "review score,\n$c_w=10$",
         "stake_standing_S100": "stake $S=100$,\nstanding", "stake_standing_S1000": "stake $S=1000$,\nstanding",
         "stake_rank_u100": "rank by stake,\nunit 100", "stake_rank_u10": "rank by stake,\nunit 10",
         "stake_rank_u1000": "rank by stake,\nunit 1000"}


def surfaces(res, fname, mechs):
    P, TAU, X = res["grids"]["p"], res["grids"]["tau"], res["grids"]["x"]
    mechs = [m for m in mechs if m in res["surfaces"]]
    fig, axs = plt.subplots(len(X), len(mechs), figsize=(1.05 * len(mechs) + 1.0, 1.25 * len(X) + 0.7), squeeze=False)
    norm = SymLogNorm(linthresh=1.0, vmin=-1e4, vmax=1e5, base=10)
    for i, x in enumerate(X):
        for j, m in enumerate(mechs):
            ax = axs[i, j]; Z = np.array(res["surfaces"][m][str(x)]["mean"])
            im = ax.imshow(Z, origin="lower", cmap="Greys", norm=norm, aspect="auto")
            if (Z > 0).any() and (Z <= 0).any():
                ax.contour(np.arange(Z.shape[1]), np.arange(Z.shape[0]), Z, levels=[0], colors="white", linewidths=2.2)
                ax.contour(np.arange(Z.shape[1]), np.arange(Z.shape[0]), Z, levels=[0], colors="black", linewidths=0.9, linestyles="--")
            lab = "+" if (Z > 0).all() else ("$-$" if (Z <= 0).all() else "")
            if lab:
                ax.text(0.5, 0.5, lab, transform=ax.transAxes, ha="center", va="center", fontsize=11,
                        color="white" if (Z > 0).all() and Z.mean() > 30 else "black")
            ax.set_xticks(range(len(TAU))); ax.set_yticks(range(len(P)))
            ax.set_xticklabels([str(t) for t in TAU] if i == len(X) - 1 else [], fontsize=5.5)
            ax.set_yticklabels([f"{p:g}" for p in P] if j == 0 else [], fontsize=5.5)
            ax.tick_params(length=1.5, pad=1)
            if i == 0:
                ax.set_title(NAMES.get(m, m), fontsize=6.5, pad=3)
            if j == 0:
                ax.set_ylabel(f"$x={x}$\n$p$", fontsize=7)
            if i == len(X) - 1:
                ax.set_xlabel(r"$\tau$", fontsize=7, labelpad=1)
    fig.subplots_adjust(left=0.075, right=0.9, top=0.86, bottom=0.11, wspace=0.12, hspace=0.14)
    cax = fig.add_axes([0.915, 0.14, 0.012, 0.68])
    cb = fig.colorbar(im, cax=cax, ticks=[-1e4, -1e3, -1e2, -10, 0, 10, 1e2, 1e3, 1e4, 1e5])
    cb.ax.tick_params(labelsize=5.5, length=1.5); cb.set_label("expected profit (price units)", fontsize=6.5)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


STY = [("o", "-", "black"), ("s", "--", "black"), ("^", ":", "black"), ("D", "-.", "black"), ("v", "-", "0.5"),
       ("x", "--", "0.5"), ("P", ":", "0.5"), ("*", "-.", "0.5"), ("<", "-", "0.72"), (">", "--", "0.72"), ("h", ":", "0.72")]


def be_axis(ax, TAU, series, PMIN=1e-3):
    top, bot = 2.2, PMIN / 2.2
    for k, (name, rows) in enumerate(series):
        mk, ls, col = STY[k % len(STY)]
        y = [top if r["code"] == "pays_at_every_p" else (bot if r["code"] == "never_pays" else r["p_star"]) for r in rows]
        off = 1 + 0.035 * (k - len(series) / 2)          # small vertical offset so overlapping lines stay visible
        ax.plot(range(len(TAU)), np.array(y) * off, marker=mk, ls=ls, color=col, lw=0.9, ms=3.5, mfc="white" if k % 2 else col, label=name)
    ax.set_yscale("log"); ax.set_ylim(bot / 1.6, top * 1.6)
    ax.axhline(1.0, color="0.8", lw=0.5); ax.axhline(PMIN, color="0.8", lw=0.5)
    ax.set_yticks([bot, 1e-3, 1e-2, 1e-1, 1, top]); ax.set_yticklabels(["never\npays", "0.001", "0.01", "0.1", "1", "pays at\nevery $p$"])
    ax.set_xticks(range(len(TAU))); ax.set_xticklabels([str(t) for t in TAU])
    ax.set_xlabel(r"revocation delay $\tau$ (rounds)"); ax.minorticks_off()


def breakeven(res, fname, mechs):
    TAU = res["grids"]["tau"]; mechs = [m for m in mechs if m in res["breakeven"]]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for ax, x in zip(axs, (10, 100)):
        be_axis(ax, TAU, [(NAMES.get(m, m).replace("\n", " "), res["breakeven"][m][str(x)]["fine"]) for m in mechs])
        ax.text(0.5, 0.22, f"$x={x}$", transform=ax.transAxes, fontsize=8, ha="center")
    axs[0].set_ylabel("break-even detection probability $p^*$")
    axs[1].legend(fontsize=5.8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.subplots_adjust(left=0.1, right=0.78, top=0.97, bottom=0.15, wspace=0.06)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def sensitivity(res, fname):
    TAU = res["grids"]["tau"]; s = res["sensitivity_conserved"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    be_axis(axs[0], TAU, [(rf"$\phi={k}$", s["phi"][k]["10"]["p_star"]) for k in ("1", "0.5", "0.25", "0.1", "0.01")])
    ser = [(f"$m={m}$, hub", s["m"][str(m)]["10"]["p_star"]) for m in (1, 3, 10, 30)]
    if s.get("m_clique"):
        ser += [(f"$m={m}$, clique", s["m_clique"][str(m)]["10"]["p_star"]) for m in (3, 10, 30)]
    be_axis(axs[1], TAU, ser)
    ser = [(f"$g={g}$", s["g"][g]["10"]["p_star"]) for g in ("0", "10", "100") if g in s["g"]]
    ser += [("entry at rank 20", s["target"]["rank20"]["10"]["p_star"]),
            ("member-only revocation", s["m_member_scope"]["10"]["10"]["p_star"])]
    be_axis(axs[2], TAU, ser)
    for ax, t in zip(axs, ("(a) net cost share $\\phi$", "(b) ring size and shape", "(c) attack edges, entry rank, scope")):
        ax.legend(fontsize=5.6, frameon=False, loc="lower right", ncol=1)
        ax.set_xlabel(t + "\n" + r"revocation delay $\tau$ (rounds)")
    axs[0].set_ylabel("break-even $p^*$, $x=10$")
    fig.subplots_adjust(left=0.1, right=0.99, top=0.97, bottom=0.2, wspace=0.05)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


if __name__ == "__main__":
    main_m = ["conserved", "conserved_clique", "raw", "tr_fixed", "tr_open1", "eigentrust", "sr_filter", "review_cw1",
              "stake_standing_S100", "stake_rank_u100"]
    be_m = ["conserved", "conserved_clique", "raw", "tr_open1", "tr_open2", "sr_filter", "review_cw0.1", "review_cw1",
            "stake_standing_S100", "stake_standing_S1000", "stake_rank_u100"]
    r = json.load(open(os.path.join(HERE, "results_profit.json")))
    surfaces(r, "profit_surfaces_forest.pdf", main_m); breakeven(r, "breakeven_forest.pdf", be_m)
    sensitivity(r, "sensitivity_conserved_forest.pdf")
    pg = os.path.join(HERE, "results_profit_playground.json")
    if os.path.exists(pg):
        r = json.load(open(pg))
        surfaces(r, "profit_surfaces_synthetic.pdf", main_m); breakeven(r, "breakeven_synthetic.pdf", be_m)
        sensitivity(r, "sensitivity_conserved_synthetic.pdf")
    print("figures written to", FIG)
