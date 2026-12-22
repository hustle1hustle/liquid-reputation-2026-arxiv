"""Four figures, one per question. Reads only out/results_*.json."""
import numpy as np, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, ROOT

FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
C = {"a": "#c0392b", "b": "#2c6fbb", "c": "#27a35a", "raw": "#7f7f7f"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "figure.dpi": 150})
LAB = {"a": "(a) naive", "b": "(b) conserved", "c": "(c) conserved + 2-hop cut"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", metadata={"Creator": None, "Producer": None,
                                                                         "CreationDate": None})
    plt.close(fig)


def eb(ax, x, cis, **kw):
    m = np.array([c["mean"] if c["mean"] is not None else np.nan for c in cis], float)
    lo = np.array([c["lo"] if c["lo"] is not None else np.nan for c in cis], float)
    hi = np.array([c["hi"] if c["hi"] is not None else np.nan for c in cis], float)
    ax.errorbar(x, m, yerr=[m - lo, hi - m], capsize=2, marker="o", ms=3, lw=1, **kw)


def fig1():
    f = load("results_q1_forest.json"); p = load("results_q1_playground.json")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.1)); fig.subplots_adjust(wspace=0.35)
    ax = axs[0]
    sp = [r for r in f["spawn_demo_w05"] if r["topo"] == "direct" and r["F"] == 10]
    for rule in "abc":
        rr = sorted([r for r in sp if r["rule"] == rule], key=lambda r: r["h"])
        ax.plot([max(r["n_sub"], 0.5) for r in rr], [r["total_mass"] for r in rr], marker="o", ms=3, color=C[rule],
                label=LAB[rule])
    ax.set_xscale("symlog", linthresh=1); ax.set_yscale("log")
    ax.set_xlabel("sub-agents spawned (F=10, depth 0-4)"); ax.set_ylabel("seed mass per root proof")
    ax.set_title("A. Forest: minted mass per proof, w=0.5"); ax.legend(frameon=False, fontsize=7)
    ax = axs[1]
    rows = [r for r in f["main_c_low10_c_soc10"] if r["w"] == 0.5 and r["m"] == 10]
    for i, rule in enumerate("abc"):
        rr = sorted([r for r in rows if r["rule"] == rule], key=lambda r: r["g"])
        eb(ax, np.array([0, 1, 2]) + (i - 1) * 0.08, [r["spend_top1"] for r in rr], color=C[rule], label=LAB[rule])
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["g=0", "g=10", "g=100"])
    ax.set_ylabel("min spend to top 1% (price units)")
    ax.set_title("B. Forest: m=10, c_low=c_social=10"); ax.legend(frameon=False, fontsize=7)
    ax = axs[2]
    for mode, col, cb in [("spend", "#444444", 0), ("joint_free", "#d68910", 10), ("joint_consistent", "#8e44ad", 10),
                          ("joint_free", "#f5b041", 100)]:
        rr = sorted([r for r in p["cost"] if r["mode"] == mode and r["c_band"] == cb and r["rule"] == "b"
                     and r["g"] == 10 and r["target"] == "top1" and r["m"] > 0], key=lambda r: r["m"])
        eb(ax, [r["m"] for r in rr], [r["cost"] for r in rr], color=col,
           label=f"{mode}" + (f", c_band={cb}" if cb else ""))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("sybils m (g=10)"); ax.set_ylabel("min cost to top 1% (USD)")
    ax.set_title("C. SYNTHETIC: single vs joint signal\n(joint_free and joint_consistent coincide at c_band=10)", fontsize=7.5); ax.legend(frameon=False, fontsize=6.5)
    save(fig, "fig1_q1_cost_of_manipulation.pdf")


def fig2():
    d = load("results_q2_matching.json")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3)); fig.subplots_adjust(wspace=0.35)
    feats = ["standing", "activity", "degree", "raw_pagerank"]
    cols = ["#2c6fbb", "#999999", "#666666", "#333333"]
    ax = axs[0]
    rows = [r for r in d["forest"]["q2"] if r["lam"] == "main"]
    lab = []
    for j, r in enumerate(sorted(rows, key=lambda r: (r["attack"], r["rule"]))):
        for i, f_ in enumerate(feats):
            c = r[f"auc_{f_}"]
            ax.bar(j + (i - 1.5) * 0.2, c["mean"], 0.2, color=cols[i], yerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]],
                   capsize=1.5, label=f_ if j == 0 else None)
        lab.append(f"{r['rule']}{' +att' if r['attack'] else ''}")
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab); ax.set_ylim(0.45, None); ax.axhline(0.5, color="k", lw=0.5)
    ax.set_ylabel("held-out AUC (interaction success)"); ax.set_title("A. Forest (simulation seeded by real data)")
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    ax = axs[1]
    rows = [r for r in d["forest"]["q2"]]
    lab = []
    for j, r in enumerate(sorted(rows, key=lambda r: (r["lam"], r["attack"], r["rule"]))):
        c = r["nested_delta"]
        ax.bar(j, c["mean"], 0.6, color=C[r["rule"]], yerr=[[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]], capsize=2)
        lab.append(f"{r['rule']}{'+att' if r['attack'] else ''}{' adj' if r['lam'] != 'main' else ''}")
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, rotation=45, fontsize=6.5)
    ax.set_ylabel("AUC gain from adding standing\n(nested, provider-grouped)"); ax.set_title("B. Nested comparison")
    save(fig, "fig2_q2_predictive_validity.pdf")


def fig3():
    d = load("results_q3.json")
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.9), sharey=False)
    for ax, kind, ttl in [(axs[0], "forest", "A. Forest (seeded by real data)"), (axs[1], "playground", "B. SYNTHETIC playground")]:
        for r in d[kind]["configs"]:
            y = np.array(r["rank_traj_median_over_seeds"])
            lab = f"gate={'paid' if r['fresh_gate'] else 'none'}, {'whitewash' if r['whitewash'] else 'no attack'}"
            ls = "--" if r["whitewash"] else "-"
            col = "#2c6fbb" if r["fresh_gate"] else "#999999"
            ax.plot(np.arange(1, len(y) + 1), y, ls=ls, color=col, label=lab)
        ax.axhline(20, color="k", lw=0.5, ls=":"); ax.text(1, 22, "shortlist (top 20)", fontsize=6)
        ax.set_yscale("log"); ax.invert_yaxis(); ax.set_xlabel("rounds since entry"); ax.set_ylabel("newcomer rank (median)")
        ax.set_title(ttl); ax.legend(frameon=False, fontsize=6)
    save(fig, "fig3_q3_cold_start.pdf")


def fig4():
    d = load("results_q4.json")
    P, TAU, X = d["p_grid"], d["tau_grid"], d["x_grid"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2)); fig.subplots_adjust(wspace=0.5)
    for ax, kind, ttl in [(axs[0], "forest", "A. Forest (seeded by real data)"), (axs[1], "playground", "B. SYNTHETIC playground")]:
        q = d[kind]
        ax.text(20, 0.012, "x=1: deterred at every p (40-round horizon)", fontsize=6, ha="right")
        cols = {1: "#999999", 10: "#2c6fbb", 100: "#c0392b"}
        for x in X:
            be = [b for b in q["break_even"] if b["x"] == x]
            ps = [b["p_star_sim"] if b["p_star_sim"] is not None else 2.0 for b in be]
            pc = [b["p_star_closed_form"] if b["p_star_closed_form"] is not None else 2.0 for b in be]
            ax.plot(TAU, ps, marker="o", ms=3, color=cols[x], label=f"x={x}: simulated")
            ax.plot(TAU, pc, ls="--", color=cols[x], label=f"x={x}: closed form")
        ax.set_yscale("log"); ax.set_xlabel("revocation delay tau (rounds)")
        ax.axhline(1.0, color="k", lw=0.5, ls=":")
        ax.set_yticks([0.01, 0.1, 1.0, 2.0]); ax.set_yticklabels(["0.01", "0.1", "1", "pays\nat p=1"])
        ax.set_ylabel("break-even detection p*\n(attack deterred for p >= p*)")
        ax.set_title(f"{ttl}\nC={q['C']['mean']:.0f}, lambda={q['lambda_per_round']['mean']:.1f}/round")
        ax.legend(frameon=False, fontsize=6, ncol=1)
    save(fig, "fig4_q4_acquire_defect.pdf")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4"]:
        globals()[f](); print("ok", f)
