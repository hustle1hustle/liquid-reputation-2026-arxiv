"""Tables, figure and LaTeX snippet for work package A9 (SYNTHETIC). Run after kdistinct.py 30 and kdistinct.py 100:
   python -I make_outputs.py"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = {N: json.load(open(os.path.join(HERE, f"results_kdistinct_N{N}.json"))) for N in (30, 100)}
L = ["ETC", "UCB", "UCB_hold", "design"]; NAME = {"ETC": "explore-then-commit", "UCB": "UCB", "UCB_hold": "UCB, hold then fill", "design": "designed windows"}
KD = {3: [1, 2, 3], 5: [1, 2, 3, 5], 10: [1, 2, 3, 5, 10]}
def g(N, k, kd, m, D, fam): return R[N]["results"][f"N={N},k={k},kd={kd},m={m},D={D},{fam}"]
fmt = lambda x: f"{x:,.0f}"
_mu = np.stack([np.random.default_rng(s).random(100) for s in range(20)]); _top = -np.sort(-_mu, 1)[:, :10]
PRIOR_TOP = float(np.sqrt(((_top - 0.5) ** 2).mean(1)).mean()); PRIOR_ALL = float(np.sqrt(((_mu - 0.5) ** 2).mean(1)).mean())
out = ["# Tables for A9 (all numbers SYNTHETIC, 20 seeds, T = 10^5 unless stated)\n", f"Prior mean 0.5 as the estimate, N = 100: RMSE {PRIOR_ALL:.3f} over all agents, {PRIOR_TOP:.3f} over the top 10%.\n"]

# Table A: N = 100, k = 5, D = 0, the snippet table
out.append("## A. N = 100, k = 5, D = 0. Regret mean [2.5%, 97.5% over seeds], slope overlap / partition, release-only RMSE all / top 10%\n")
out.append("| learner | k_d | m | regret overlap | regret partition | slope o / p | exp.-aware RMSE o / p | 3rd party overlap all / top | 3rd party partition all / top |\n|---|---|---|---|---|---|---|---|---|")
tex = []
for l in L:
    first = True
    for kd in KD[5]:
        for m in (1, 5, 20):
            if kd == 5 and m == 5 and l != "UCB_hold": continue  # identical to m = 1 except for hold then fill, whose hold length is m
            o = g(100, 5, kd, m, 0, "overlap")[l]; p = g(100, 5, kd, m, 0, "partition")[l]; ro = o["regret_by_T"][-1]; rp = p["regret_by_T"][-1]
            out.append(f"| {NAME[l]} | {kd} | {m} | {fmt(ro[0])} [{fmt(ro[1])}, {fmt(ro[2])}] | {fmt(rp[0])} [{fmt(rp[1])}, {fmt(rp[2])}] | {o['slope']:.2f} / {p['slope']:.2f} | {o['rmse_exposure_aware'][0]:.3f} / {p['rmse_exposure_aware'][0]:.3f} | {o['rmse_release_only'][0]:.3f} / {o['rmse_release_only_top10pct'][0]:.3f} | {p['rmse_release_only'][0]:.3f} / {p['rmse_release_only_top10pct'][0]:.3f} |")
            if m == 5 and kd in (2, 3): continue  # the snippet keeps m = 1 and m = 20 for k_d > 1
            ms = "1, 5" if (kd == 5 and m == 1 and l != "UCB_hold") else str(m)
            tex.append(f"{NAME[l] if first else ''} & {kd} & {ms} & {fmt(ro[0]).replace(',', '{,}')} & {fmt(rp[0]).replace(',', '{,}')} & {o['slope']:.2f} / {p['slope']:.2f} & {o['rmse_release_only'][0]:.3f} / {o['rmse_release_only_top10pct'][0]:.3f} & {p['rmse_release_only'][0]:.3f} / {p['rmse_release_only_top10pct'][0]:.3f} \\\\")
            first = False
    tex.append("\\addlinespace")
tex = tex[:-1]

# Table B: ratio of regret to the individual-feedback baseline (UCB, k_d = 1, m = 1, same N, k, D, family)
out.append("\n## B. Regret at T = 10^5 divided by the individual-feedback baseline (UCB, k_d = 1, m = 1, same N, k, D, family); partition family. Entries: m = 1 / 5 / 20, slope in brackets for m = 1 / 5 / 20\n")
out.append("| N | k | D | learner | " + " | ".join(f"k_d = {x}" for x in (1, 2, 3, 5, 10)) + " |\n|---|---|---|---|---|---|---|---|---|")
ratios = {}
for N in (30, 100):
    for k in (3, 5, 10):
        for D in (0, 100):
            for fam in ("partition", "overlap"):
                base = g(N, k, 1, 1, D, fam)["UCB"]["regret_by_T"][-1][0]
                for l in L:
                    cells = []
                    for kd in (1, 2, 3, 5, 10):
                        if kd not in KD[k]: cells.append(""); continue
                        rr = [g(N, k, kd, m, D, fam)[l]["regret_by_T"][-1][0] / base for m in (1, 5, 20)]; ss = [g(N, k, kd, m, D, fam)[l]["slope"] for m in (1, 5, 20)]
                        ratios[(N, k, D, fam, l, kd)] = (rr, ss)
                        cells.append(" / ".join(f"{x:.2f}" for x in rr) + " (" + " / ".join(f"{x:.2f}" for x in ss) + ")")
                    if fam == "partition": out.append(f"| {N} | {k} | {D} | {NAME[l]} | " + " | ".join(cells) + " |")
out.append("\n## B2. The same, overlap family\n\n| N | k | D | learner | " + " | ".join(f"k_d = {x}" for x in (1, 2, 3, 5, 10)) + " |\n|---|---|---|---|---|---|---|---|---|")
for N in (30, 100):
    for k in (3, 5, 10):
        for D in (0, 100):
            for l in L:
                cells = [(" / ".join(f"{x:.2f}" for x in ratios[(N, k, D, "overlap", l, kd)][0]) + " (" + " / ".join(f"{x:.2f}" for x in ratios[(N, k, D, "overlap", l, kd)][1]) + ")") if kd in KD[k] else "" for kd in (1, 2, 3, 5, 10)]
                out.append(f"| {N} | {k} | {D} | {NAME[l]} | " + " | ".join(cells) + " |")

# Table C: observers, D = 0, all N and k, learner (d) and ETC; m = 1 / 5 / 20
for l in ("design", "ETC", "UCB", "UCB_hold"):
    out.append(f"\n## C ({NAME[l]}). Observers at T = 10^5, D = 0. Each cell m = 1 / 5 / 20. ea = exposure-aware RMSE (all agents), tp = release-only RMSE all agents, top = release-only RMSE on the top 10%\n")
    out.append("| N | k | k_d | ea overlap | ea partition | tp overlap | top overlap | tp partition | top partition |\n|---|---|---|---|---|---|---|---|---|")
    for N in (30, 100):
        for k in (3, 5, 10):
            for kd in KD[k]:
                c = lambda fam, f: " / ".join(f"{g(N, k, kd, m, 0, fam)[l][f][0]:.3f}" for m in (1, 5, 20))
                out.append(f"| {N} | {k} | {kd} | {c('overlap', 'rmse_exposure_aware')} | {c('partition', 'rmse_exposure_aware')} | {c('overlap', 'rmse_release_only')} | {c('overlap', 'rmse_release_only_top10pct')} | {c('partition', 'rmse_release_only')} | {c('partition', 'rmse_release_only_top10pct')} |")

out.append("\n## C2. The single best agent, N = 100, k = 5, D = 0, T = 10^5: RMSE of the release-only third party / of the exposure-aware observer. Each cell m = 1 / 5 / 20\n\n| learner | k_d | third party, overlap | third party, partition | exposure-aware, partition |\n|---|---|---|---|---|")
for l in L:
    for kd in KD[5]:
        c = lambda fam, f: " / ".join(f"{g(100, 5, kd, m, 0, fam)[l][f]:.3f}" for m in (1, 5, 20))
        out.append(f"| {NAME[l]} | {kd} | {c('overlap', 'rmse_release_only_best_agent')} | {c('partition', 'rmse_release_only_best_agent')} | {c('partition', 'rmse_exposure_aware_best_agent')} |")
out.append("\n## C3. Overlap family, the two release-only attacks separately (all agents / top 10%), N = 100, k = 5, D = 0, m = 1 and m = 20\n\n| learner | k_d | m | decode | cohort mean |\n|---|---|---|---|---|")
for l in L:
    for kd in KD[5]:
        for m in (1, 20):
            b = g(100, 5, kd, m, 0, "overlap")[l]["release_only_by_attack_all_top10"]
            out.append(f"| {NAME[l]} | {kd} | {m} | {b['decode'][0]:.3f} / {b['decode'][1]:.3f} | {b['cohort_mean'][0]:.3f} / {b['cohort_mean'][1]:.3f} |")
# Table D: effect of delay
out.append("\n## D. Delay: regret at D = 100 divided by regret at D = 0 (T = 10^5), median and range over all (N, k, k_d, m, family)\n\n| learner | median | min | max |\n|---|---|---|---|")
for l in L:
    v = [R[N]["results"][key.replace("D=0", "D=100")][l]["regret_by_T"][-1][0] / r[l]["regret_by_T"][-1][0] for N in (30, 100) for key, r in R[N]["results"].items() if ",D=0," in key]
    out.append(f"| {NAME[l]} | {np.median(v):.3f} | {min(v):.3f} | {max(v):.3f} |")
# Table E: design audit and filler shares
out.append("\n## E. Learner (d): composition matrix of the first k windows of one cohort, and realized windows (N = 100, D = 0, partition)\n\n| k | k_d | m | first hold | rank | condition number | share of exposures that are fillers | publications of partition cohorts | longest window | exposure-aware RMSE |\n|---|---|---|---|---|---|---|---|---|---|")
for k in (3, 5, 10):
    for kd in KD[k]:
        for m in (1, 5, 20):
            a = R[100]["design_audit"][f"k={k},kd={kd},m={m}"]; r = g(100, k, kd, m, 0, "partition")["design"]
            out.append(f"| {k} | {kd} | {m} | {a['hold']} | {a['rank_designed']} | {a['condition_number']} | {r['share_exposures_filler']:.4f} | {r['partition_publications']:.0f} | {r['longest_partition_window']:.0f} | {r['rmse_exposure_aware'][0]:.3f} |")
if os.path.exists(os.path.join(HERE, "results_sensitivity_design.json")):
    Sx = json.load(open(os.path.join(HERE, "results_sensitivity_design.json")))
    out.append("\n## F. Sensitivity of learner (d), N = 100, k = 5, D = 0, partition: regret at T = 10^5 (slope)\n\n| k_d | m | first hold at least | growth | fillers | regret | slope | filler share |\n|---|---|---|---|---|---|---|---|")
    for key, r in Sx["results"].items():
        p = dict(x.split("=") for x in key.split(","))
        out.append(f"| {p['kd']} | {p['m']} | {p['hmin']} | {p['rho']} | {p['filler'].replace('_', ' ')} | {fmt(r['regret_by_T'][-1][0])} | {r['slope']:.2f} | {r['share_exposures_filler']:.4f} |")
open(os.path.join(HERE, "tables.md"), "w").write("\n".join(out) + "\n")

# Figure: regret against the release-only error on the top 10%, N = 100, k = 5, D = 0
MK = {"ETC": "s", "UCB": "o", "UCB_hold": "^", "design": "D"}; FC = {"ETC": "white", "UCB": "0.6", "UCB_hold": "white", "design": "black"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
for a, fam in zip(ax, ("overlap", "partition")):
    for l in L:
        xs, ys = [], []
        for kd in KD[5]:
            for m in (1, 5, 20):
                if kd == 5 and m == 5: continue
                r = g(100, 5, kd, m, 0, fam)[l]; x = r["rmse_release_only_top10pct"][0]; y = r["regret_by_T"][-1][0]; xs.append(x); ys.append(y)
                a.annotate(f"{kd},{m}", (x, y), textcoords="offset points", xytext=(4, 3), fontsize=6)
        a.scatter(xs, ys, marker=MK[l], facecolors=FC[l], edgecolors="black", s=34, linewidths=0.8, label=NAME[l], zorder=3)
    a.axhline(g(100, 5, 1, 1, 0, fam)["UCB"]["regret_by_T"][-1][0], color="0.5", lw=0.7, ls=":"); a.axvline(PRIOR_TOP, color="0.5", lw=0.7, ls="--")
    a.set_yscale("log"); a.set_xscale("log"); a.set_xlim(0.004, 0.6); a.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.45]); a.set_xticklabels(["0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.45"]); a.minorticks_off(); a.set_yticks([2000, 3000, 5000, 10000, 20000, 50000]); a.set_yticklabels(["2,000", "3,000", "5,000", "10,000", "20,000", "50,000"]); a.set_xlabel("release-only third party, RMSE on the top 10% of agents"); a.set_title(f"{fam} family", fontsize=10)
ax[0].set_ylabel("regret at $T = 10^5$"); ax[0].legend(fontsize=7, loc="upper left", frameon=False)
fig.text(0.5, 0.005, "Labels: $k_d$, $m$. Dotted: UCB with individual feedback ($k_d = 1$, $m = 1$). Dashed: error of the prior mean on the top 10%. SYNTHETIC, $N = 100$, $k = 5$, $D = 0$, 20 seeds.", ha="center", fontsize=7)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(HERE, "fig_regret_vs_thirdparty_top10.pdf")); 
if os.environ.get("A9_PREVIEW"): fig.savefig(os.environ["A9_PREVIEW"], dpi=110)

cap = ("Synthetic simulator, exposure model with the release rule of Problem~\\ref{prob:cohort}: a cohort's sum and count are republished only when at least $k_d$ distinct members and at least $m$ exposures have accrued since its last publication. "
       "$N = 100$ agents, cohorts of size $k = 5$, $T = 10^5$, $D = 0$, 20 seeds. Regret: mean over seeds on the full-rank overlapping family and on the partition; slope: log--log slope of mean regret over $T \\in \\{10^3, \\dots, 10^5\\}$ (overlap / partition). "
       "RMSE: error on individual means of a third party who sees only the publications, over all agents / over the top 10\\%; the prior mean gives $0.289$ / $0.45$. "
       "Hold then fill: the index-maximizing agent is exposed $m$ times, then the $k_d - 1$ cohort members of highest index once each. Designed windows: the hold grows geometrically and the fillers rotate cyclically. At $k_d = 5$ the rows $m = 1$ and $m = 5$ coincide for every learner except hold then fill, for which both are shown.")
snip = ["% SYNTHETIC. Generated by kdistinct/make_outputs.py", "\\begin{table}[t]", "\\centering\\small", "\\caption{" + cap + "}", "\\label{tab:kdistinct}", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{@{}lrrrrccc@{}}", "\\toprule", " & & & \\multicolumn{2}{c}{regret} & & \\multicolumn{2}{c}{third-party RMSE, all / top 10\\%} \\\\", "\\cmidrule(lr){4-5}\\cmidrule(l){7-8}",
        "learner & $k_d$ & $m$ & overlap & partition & slope & overlap & partition \\\\", "\\midrule"] + tex + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(HERE, "snippet_kdistinct.tex"), "w").write("\n".join(snip) + "\n")
print("ok", len(out), "table lines")
