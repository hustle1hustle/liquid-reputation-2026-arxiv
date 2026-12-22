"""B2 plotting subset adapted from REP Bench attack_profit/figs_profit.py (Apache-2.0).
Changes include numeric array input, current paper labels and removal of other plots.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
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
    P, TAU, X = res["p"], res["tau"], res["x"]
    fig, axs = plt.subplots(len(X), len(mechs), figsize=(1.05 * len(mechs) + 1.0, 1.25 * len(X) + 0.7), squeeze=False)
    norm = SymLogNorm(linthresh=1.0, vmin=-1e4, vmax=1e5, base=10)
    for i, x in enumerate(X):
        for j, m in enumerate(mechs):
            ax = axs[i, j]; Z = np.array(res["mean"][i][j])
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
    fig.savefig(fname, metadata={"CreationDate": None}); plt.close(fig)


STY = [("o", "-", "black"), ("s", "--", "black"), ("^", ":", "black"), ("D", "-.", "black"), ("v", "-", "0.5"),
       ("x", "--", "0.5"), ("P", ":", "0.5"), ("*", "-.", "0.5"), ("<", "-", "0.72"), (">", "--", "0.72"), ("h", ":", "0.72")]


PMIN = 1e-3
TOP, BOTTOM = 2.2, PMIN / 2.2


def be_axis(ax, TAU, series):
    top, bot = TOP, BOTTOM
    for k, (name, y) in enumerate(series):
        mk, ls, col = STY[k % len(STY)]
        off = 1 + 0.035 * (k - len(series) / 2)          # small vertical offset so overlapping lines stay visible
        ax.plot(range(len(TAU)), np.array(y) * off, marker=mk, ls=ls, color=col, lw=0.9, ms=3.5, mfc="white" if k % 2 else col, label=name)
    ax.set_yscale("log"); ax.set_ylim(bot / 1.6, top * 1.6)
    ax.axhline(1.0, color="0.8", lw=0.5); ax.axhline(PMIN, color="0.8", lw=0.5)
    ax.set_yticks([bot, 1e-3, 1e-2, 1e-1, 1, top]); ax.set_yticklabels(["never\npays", "0.001", "0.01", "0.1", "1", "pays at\nevery $p$"])
    ax.set_xticks(range(len(TAU))); ax.set_xticklabels([str(t) for t in TAU])
    ax.set_xlabel(r"revocation delay $\tau$ (rounds)"); ax.minorticks_off()


def breakeven(res, fname, mechs):
    TAU = res["tau"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    for i, (ax, x) in enumerate(zip(axs, (10, 100))):
        be_axis(ax, TAU, [(NAMES.get(m, m).replace("\n", " "), res["break_y"][i][j]) for j, m in enumerate(mechs)])
        ax.text(0.5, 0.22, f"$x={x}$", transform=ax.transAxes, fontsize=8, ha="center")
    axs[0].set_ylabel("break-even detection probability $p^*$")
    axs[1].legend(fontsize=5.8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.subplots_adjust(left=0.1, right=0.78, top=0.97, bottom=0.15, wspace=0.06)
    fig.savefig(fname, metadata={"CreationDate": None}); plt.close(fig)

MAIN = ["conserved", "conserved_clique", "raw", "tr_fixed", "tr_open1", "eigentrust", "sr_filter", "review_cw1",
              "stake_standing_S100", "stake_rank_u100"]
BREAK = ["conserved", "conserved_clique", "raw", "tr_open1", "tr_open2", "sr_filter", "review_cw0.1", "review_cw1",
            "stake_standing_S100", "stake_standing_S1000", "stake_rank_u100"]


def validate(res):
    shapes = {"p": (7,), "tau": (6,), "x": (3,),
              "mean": (3, len(MAIN), 7, 6), "break_y": (2, len(BREAK), 6)}
    if res.keys() != shapes.keys():
        raise ValueError("Expected exactly the five B2 arrays")
    for key, shape in shapes.items():
        a = np.asarray(res[key])
        if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
            raise ValueError(f"Bad B2 array: {key}")
    if (res["x"] != [1, 10, 100] or res["tau"] != [0, 1, 2, 5, 10, 20]
            or res["p"] != [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]):
        raise ValueError("Unexpected B2 grid")
    y = np.asarray(res["break_y"])
    if not ((y == TOP) | (y == BOTTOM) | ((PMIN <= y) & (y <= 1))).all():
        raise ValueError("Invalid break-even ordinate")


def draw(folder):
    res = json.loads(Path(__file__).with_name("b2.json").read_bytes())
    validate(res)
    folder.mkdir(parents=True, exist_ok=True)
    surfaces(res, folder / "b2_profit_surfaces.pdf", MAIN)
    breakeven(res, folder / "b2_breakeven.pdf", BREAK)


if __name__ == "__main__":
    draw(Path.cwd())
