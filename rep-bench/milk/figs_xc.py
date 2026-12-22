"""A8 figures from results_xc.json and results_milk.json (forest: SIMULATION SEEDED BY REAL DATA).
Greyscale-safe, no titles with claims. Usage: python figs_xc.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
NAMES = {"conserved": "standing, conserved (hub ring)", "conserved_clique": "standing, conserved (clique ring)",
         "tr_open1": r"TrustRank, seeds mass$\geq$1", "tr_open2": r"TrustRank, seeds mass$\geq$2",
         "stake_S10": "stake $S/c=10$, standing", "stake_S100": "stake $S/c=100$, standing",
         "review_cw0.01": "review score, $c_w/c=0.01$", "review_cw0.1": "review score, $c_w/c=0.1$",
         "beta_cw0.01": "Beta reputation, $c_w/c=0.01$", "beta_cw0.1": "Beta reputation, $c_w/c=0.1$",
         "stake_rank_u10": "rank by stake, unit$/c=10$"}
STY = [("o", "-", "black"), ("s", "--", "black"), ("^", ":", "black"), ("D", "-.", "black"), ("v", "-", "0.45"),
       ("x", "--", "0.45"), ("P", ":", "0.45"), ("*", "-.", "0.45"), ("<", "-", "0.68"), (">", "--", "0.68"), ("h", ":", "0.68")]


def fig_rstar(res):
    TAU = res["grids"]["tau"]; M = res["mechanisms"]
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for (key, nm), (mk, ls, col) in zip([(k, n) for k, n in NAMES.items() if k in M], STY):
        y, lo, hi = [], [], []
        for t in TAU:
            v = M[key]["r_star"][f"p=0.1,tau={t}"]
            ok = v["code"] == "ok"
            y.append(v["r_star"]["mean"] if ok else np.nan)
            lo.append(v["r_star"]["lo"] if ok and v["r_star"]["lo"] is not None else np.nan)
            hi.append(v["r_star"]["hi"] if ok and v["r_star"]["hi"] is not None else np.nan)
        ax.plot(range(len(TAU)), y, marker=mk, ls=ls, color=col, lw=1.0, ms=3.5, label=nm)
        if key == "conserved":
            ax.fill_between(range(len(TAU)), lo, hi, color="0.85", lw=0, zorder=0)
    ax.axhline(1.0, color="0.6", lw=0.5)
    ax.set_yscale("log"); ax.set_xticks(range(len(TAU))); ax.set_xticklabels([str(t) for t in TAU])
    ax.set_xlabel(r"revocation delay $\tau$ (rounds)"); ax.set_ylabel(r"break-even ratio $r^* = (x/c)^*$ at $p = 0.1$")
    ax.legend(fontsize=5.8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.subplots_adjust(left=0.11, right=0.64, top=0.97, bottom=0.14)
    fig.savefig(os.path.join(FIG, "rstar_tau_p01.pdf")); plt.close(fig)


def fig_pstar(res):
    R = np.array(res["grids"]["r"]); M = res["mechanisms"]
    TOP, BOT = 2.2, 4.5e-4
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for n_, ((key, nm), (mk, ls, col)) in enumerate(zip([(k, n) for k, n in NAMES.items() if k in M], STY)):
        d = M[key]["p_star_by_r"]["2"]
        y = np.array([TOP if c == "pays_at_every_p" else BOT if c == "never_pays" else v for v, c in zip(d["p_star"], d["code"])], float)
        y = y * (1 + 0.012 * (n_ - 5)) if True else y        # small vertical offset so that curves on the bands stay visible
        ax.plot(R, y, marker=mk, ls=ls, color=col, lw=1.0, ms=3.0, markevery=(n_ % 8, 8), label=nm)
    ax.axhline(1.0, color="0.6", lw=0.5); ax.axhline(1e-3, color="0.6", lw=0.5)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(3e-4, 3.2); ax.set_xlim(R[0], R[-1])
    ax.set_yticks([BOT, 1e-3, 1e-2, 1e-1, 1, TOP]); ax.set_yticklabels(["deters at\nevery $p$", "0.001", "0.01", "0.1", "1", "no $p$\ndeters"], fontsize=6)
    ax.set_xlabel(r"$r = x/c$ (extraction per fraud over the price of one fact)"); ax.set_ylabel(r"break-even detection probability $p^*$ at $\tau = 2$")
    ax.legend(fontsize=5.8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.subplots_adjust(left=0.13, right=0.64, top=0.97, bottom=0.14)
    fig.savefig(os.path.join(FIG, "pstar_r_tau2.pdf")); plt.close(fig)


def fig_milk(res):
    V = res["variants"]
    keys = [("conserved", "standing, conserved"), ("review_cw0.01", "review score"), ("beta_cw0.01", "Beta reputation"), ("tr_fixed", "TrustRank, fixed set")]
    confs = [("h=0,qh=None", "$h=0$", "black", "-", "o"), ("h=20,qh=0.9", "$h=20$, $q_h=0.9$", "0.35", "--", "s"), ("h=50,qh=0.9", "$h=50$, $q_h=0.9$", "0.35", ":", "^"),
             ("h=20,qh=0.5", "$h=20$, $q_h=0.5$", "0.65", "--", "D"), ("h=50,qh=0.5", "$h=50$, $q_h=0.5$", "0.65", ":", "v")]
    fig, axs = plt.subplots(1, len(keys), figsize=(7.0, 2.4))
    lab = ["first\nround", "first 10\nrounds", "last 10\nrounds"]
    for ax, (k, nm) in zip(axs, keys):
        for c, cl, col, ls, mk in confs:
            d = V[k]["configs"][c]
            f = [d["fraud_selections_first_round"], d["fraud_selections_per_round_first10"], d["fraud_selections_per_round_last10"]]
            y = [v["mean"] for v in f]
            ax.errorbar(range(3), y, yerr=[[v["mean"] - v["lo"] for v in f], [v["hi"] - v["mean"] for v in f]], color=col, ls=ls, marker=mk, ms=3, lw=0.9,
                        elinewidth=0.5, capsize=1.5, label=cl)
        ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=6); ax.set_xlim(-0.3, 2.3)
        ax.text(0.5, 1.03, nm, transform=ax.transAxes, ha="center", fontsize=7); ax.set_ylim(bottom=0)
    axs[0].set_ylabel("fraudulent selections per round\nafter defection", fontsize=6.5); axs[-1].legend(fontsize=5.5, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.17, wspace=0.28)
    fig.savefig(os.path.join(FIG, "milk_selections.pdf")); plt.close(fig)


if __name__ == "__main__":
    fig_rstar(json.load(open(os.path.join(HERE, "results_xc.json"))))
    fig_pstar(json.load(open(os.path.join(HERE, "results_xc.json"))))
    if os.path.exists(os.path.join(HERE, "results_milk.json")):
        fig_milk(json.load(open(os.path.join(HERE, "results_milk.json"))))
    print("figures written")
