"""Redraw supplement figures S4 and S6 from plotted simulation summaries.
Adapted from REP Bench lockin/analyze_lockin.py, Copyright 2026 REP Labs.
SPDX-License-Identifier: Apache-2.0
Changes: keep two plotters, use reduced plotting fields and paper filenames.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORLDS = ("forest", "playground")
def label(pol, eps):
    return "standing" if pol == "standing" else ("thompson" if pol == "thompson" else f"reserve_{eps:g}")


STY = {"standing": dict(color="#000000", ls="-", marker="o"), "reserve_0.02": dict(color="#555555", ls="--", marker="s"),
       "reserve_0.1": dict(color="#777777", ls="-.", marker="^"), "reserve_0.2": dict(color="#999999", ls=":", marker="D"),
       "thompson": dict(color="#b0b0b0", ls="-", marker="x")}
LAB = {"standing": "standing only", "reserve_0.01": r"reserved slot $\varepsilon=0.01$", "reserve_0.02": r"reserved slot $\varepsilon=0.02$",
       "reserve_0.05": r"reserved slot $\varepsilon=0.05$", "reserve_0.1": r"reserved slot $\varepsilon=0.1$",
       "reserve_0.2": r"reserved slot $\varepsilon=0.2$", "thompson": "Thompson sampling"}
META = {"Creator": None, "Producer": None, "CreationDate": None}


def rc():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def fig_head(res):
    rc()
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.2)); fig.subplots_adjust(wspace=0.3, hspace=0.42)
    hs = {"standing": STY["standing"], "reserve_0.1": STY["reserve_0.1"], "thompson": STY["thompson"]}
    for i, kind in enumerate(WORLDS):
        if kind not in res or not res[kind]["head"]:
            continue
        for jj, (name, st) in enumerate(hs.items()):
            r = next((x for x in res[kind]["head"] if label(x["policy"], x["eps"]) == name), None)
            if r is None:
                continue
            lev = np.array(r["levels"], float); off = (jj - 1) * 6
            last = res["horizon"]
            for ax, rows, yl in ((axs[0, i], r["top20"], f"share in the top 20 at round {last}"),
                                 (axs[1, i], r["sel_mean"], "selections received over the horizon")):
                m = np.array([q["mean"] for q in rows]); lo = np.array([q["lo"] for q in rows]); hi = np.array([q["hi"] for q in rows])
                ax.errorbar(lev + off, m, yerr=[m - lo, hi - m], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4,
                            lw=1.2, capsize=2, label=LAB[name])
                ax.set_xlabel("randomised head start (interactions)"); ax.set_ylabel(yl); ax.set_xticks(lev)
        axs[0, i].set_ylim(-0.04, 1.04)
        axs[0, i].set_title(f"{'AB'[i]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
        axs[1, i].set_title(f"{'CD'[i]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
    axs[0, 0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.savefig("b3_headstart.pdf", bbox_inches="tight", metadata=META); plt.close(fig)


def fig_discovery(res):
    rc()
    fig, axs = plt.subplots(2, 3, figsize=(10.4, 5.4)); fig.subplots_adjust(wspace=0.36, hspace=0.45)
    for i, kind in enumerate(WORLDS):
        if kind not in res:
            continue
        w = res[kind]
        rows = [r for r in w["main"] if r["policy"] != "thompson"]
        rows.sort(key=lambda r: r["eps"])
        ts = next(r for r in w["main"] if r["policy"] == "thompson")
        xs = list(range(len(rows))); H = res["horizon"]
        ax = axs[i, 0]
        for x, r in zip(xs, rows):
            hit = r["rounds_shortlist"]; nc = res["n_seeds"] - len(hit)
            ax.plot([x] * len(hit), hit, "o", color="#000000", ms=3.5, alpha=0.75)
            if nc:
                ax.plot([x], [H], "o", mfc="none", color="#000000", ms=6)
                ax.annotate(f"{nc}/{res['n_seeds']}", (x, H), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5)
            if r["median_rounds_shortlist"] is not None:
                ax.plot([x - 0.3, x + 0.3], [r["median_rounds_shortlist"]] * 2, color="#000000", lw=1.5)
        if ts is not None:
            x = len(rows); hit = ts["rounds_shortlist"]; nc = res["n_seeds"] - len(hit)
            ax.plot([x] * len(hit), hit, "x", color="#555555", ms=4)
            if nc:
                ax.plot([x], [H], "o", mfc="none", color="#555555", ms=6)
                ax.annotate(f"{nc}/{res['n_seeds']}", (x, H), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5)
            if ts["median_rounds_shortlist"] is not None:
                ax.plot([x - 0.3, x + 0.3], [ts["median_rounds_shortlist"]] * 2, color="#555555", lw=1.5)
        ax.set_xticks(list(range(len(rows) + (ts is not None))))
        ax.set_xticklabels([f"{r['eps']:g}" for r in rows] + (["TS"] if ts is not None else []))
        ax.set_ylim(0, H * 1.12); ax.set_xlabel(r"exploration rate $\varepsilon$ (TS: Thompson sampling)")
        ax.set_ylabel("rounds until the best newcomer\nis shortlisted (open: censored)")
        ax = axs[i, 1]
        m = np.array([r["matching_quality"]["mean"] for r in rows]); lo = np.array([r["matching_quality"]["lo"] for r in rows])
        hi = np.array([r["matching_quality"]["hi"] for r in rows])
        ax.errorbar(xs, m, yerr=[m - lo, hi - m], color="#000000", marker="o", ms=4, lw=1.2, capsize=2)
        if ts is not None:
            q = ts["matching_quality"]
            ax.errorbar([len(rows)], [q["mean"]], yerr=[[q["mean"] - q["lo"]], [q["hi"] - q["mean"]]], color="#555555", marker="x", ms=5, capsize=2)
        ax.set_xticks(list(range(len(rows) + (ts is not None))))
        ax.set_xticklabels([f"{r['eps']:g}" for r in rows] + (["TS"] if ts is not None else []))
        ax.set_xlabel(r"exploration rate $\varepsilon$"); ax.set_ylabel("matching quality\n(mean success probability)")
        ax = axs[i, 2]
        for r in rows + ([ts] if ts is not None else []):
            y = r["mean_rounds_censored"]; x = r["loss"]
            mk = "x" if r["policy"] == "thompson" else "o"
            ax.errorbar([x], [y["mean"]], yerr=[[y["mean"] - y["lo"]], [y["hi"] - y["mean"]]], color="#000000" if mk == "o" else "#555555",
                        marker=mk, ms=4, capsize=2, mfc="none" if not r["rounds_shortlist"] else None)
            ax.annotate("TS" if mk == "x" else f"{r['eps']:g}", (x, y["mean"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
        ax.axvline(0, color="#cccccc", lw=0.6); ax.set_xlabel("matching quality lost against standing only\n(negative: gained)")
        ax.set_ylabel(f"mean rounds to shortlist\n(censored at {H})"); ax.set_ylim(0, H * 1.08)
        for j in range(3):
            axs[i, j].set_title(f"{'ABCDEF'[3 * i + j]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
    fig.savefig("b3_discovery.pdf", bbox_inches="tight", metadata=META); plt.close(fig)



if __name__ == "__main__":
    points = json.loads((HERE / "points.json").read_text())
    fig_head(points)
    fig_discovery(points)
