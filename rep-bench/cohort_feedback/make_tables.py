"""Builds the tables (markdown for RESULTS.md, booktabs snippets) and the figure from the result JSON files.
Run: python -I make_tables.py"""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f = lambda x, d=2: f"{x:,.{d}f}".replace(",", "{,}")
md = []
zf = lambda v: f"{round(v, 1) + 0.0:.1f}"

# ---------- Part 1
p1 = json.load(open("results_part1_smoothness.json")); S1 = p1["signals"]
ROWS = [("payment", "payment (any fee paid)"), ("trading_volume_level", "trading volume level"), ("onchain_level", "on-chain attestation level"),
        ("social_level", "social attestation level"), ("trading_attested", "trading attested")]
for T in ("W38", "W39", "W40"): ROWS.append((f"invites_after_{T}", f"invites someone after {T}"))
for T in ("W38", "W39", "W40"): ROWS.append((f"n_invitees_after_{T}", f"number of invitees after {T}"))
for T in ("W38", "W39", "W40"): ROWS.append((f"new_attestation_after_{T}", f"new attestation after {T} (dated users)"))
tex = [r"\begin{table}[t]", r"\centering\small",
       r"\caption{Real data. Smoothness per signal on the sibling-pooled largest tree of the invite forest (observed nodes, induced subgraph): Rayleigh ratio $y^{\top} L y / y^{\top} y$ of the centred signal against 500 permutations within degree bins; $z$ below zero is smoother than the degree profile implies. $z_{\mathrm{tree}}$ is the same test on the unpooled largest tree. Low-frequency share is the part of the centred signal's energy in the 50 Laplacian eigenvectors of smallest eigenvalue, with its mean under the same permutations in parentheses. Outcomes after week $T$ are evaluated on the graph as of $T$.}",
       r"\label{tab:smoothness}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
       r"signal & $n$ & mean & Rayleigh & null mean & $z$ & $z_{\mathrm{tree}}$ & low-freq.\ share (null) \\", r"\midrule"]
md += ["### Table 1. Smoothness per signal (REAL DATA). Pooled tree, observed-induced; 500 within-degree-bin permutations", "",
       "| signal | graph | n | mean | Rayleigh (centred) | null mean | z (degree-binned) | p smoother | z (unbinned null) | z, largest tree (degree-binned) | z, largest tree (unbinned) | low-freq share k=50 | its null mean | share k=200 |", "|" + "---|" * 14]
for i, (k, name) in enumerate(ROWS):
    s = S1[k]; a = s["pooled_tree/observed_induced"]; b = s["largest_tree/observed_induced"]; lf = s["pooled_tree/lowfreq"]
    if i in (5, 8, 11): tex.append(r"\addlinespace")
    tex.append(f"{name} & {f(a['n'], 0)} & {a['mean']:.3f} & {a['rayleigh']:.3f} & {a['null_degree']['mean']:.3f} & ${zf(a['null_degree']['z'])}$ & ${zf(b['null_degree']['z'])}$ & {lf['k=50']['share']:.3f} ({lf['k=50']['null_mean']:.3f}) \\\\")
    md.append(f"| {name} | {s['graph']} | {a['n']} | {a['mean']:.4f} | {a['rayleigh']:.4f} | {a['null_degree']['mean']:.4f} | {a['null_degree']['z']} | {a['null_degree']['p_one_sided_smoother']:.3f} | {a['null_unbinned']['z']} | {b['null_degree']['z']} | {b['null_unbinned']['z']} | {lf['k=50']['share']:.4f} | {lf['k=50']['null_mean']:.4f} | {lf['k=200']['share']:.4f} |")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open("snippet_smoothness.tex", "w").write("\n".join(tex) + "\n")
md += ["", "### Table 1b. All graph and missing-value variants (REAL DATA): Rayleigh, degree-binned null mean, z", "", "| signal | largest tree, observed-induced | largest tree, imputed mean | pooled tree, observed-induced | pooled tree, imputed mean |", "|---|---|---|---|---|"]
for k, s in S1.items():
    cell = lambda key: (f"{s[key]['rayleigh']:.3f} / {s[key]['null_degree']['mean']:.3f} / z={s[key]['null_degree']['z']} (n={s[key]['n']})" if key in s and s[key] else "same as observed-induced")
    md.append(f"| {k} | {cell('largest_tree/observed_induced')} | {cell('largest_tree/impute_mean')} | {cell('pooled_tree/observed_induced')} | {cell('pooled_tree/impute_mean')} |")
md.append("")

# ---------- Part 2
try:
    p2 = json.load(open("results_part2_effdim.json")); G2 = p2["graphs"]
    def cell(g, key):
        v = g[key]
        if not isinstance(v, dict): return f(v, 0), v
        return (f(v["mean"], 0) if v["min"] == v["max"] else f"{f(v['mean'], 0)} [{f(v['min'], 0)}, {f(v['max'], 0)}]"), v["mean"]
    md += ["### Table 2. Effective dimension d at T = 10^4 (sqrt(T) = 100). First row REAL DATA; all other rows HYPOTHETICAL graphs on the same 3,280 nodes; mean [min, max] over 5 seeds", "",
           "| graph | edges | mean degree | d, gamma=0.01 | d, gamma=1 | Laplacian eigenvalues below 9.97 | d < 100 (both gamma) | d at T=10^3 (g=1; sqrt 31.6) | d at T=10^5 (g=1; sqrt 316) |", "|" + "---|" * 9]
    for name, g in G2.items():
        d1, v1 = cell(g, "d,T=10000,gamma=0.01"); d2, v2 = cell(g, "d,T=10000,gamma=1.0")
        md.append(f"| {name} | {cell(g, 'edges')[0]} | {cell(g, 'mean_degree')[1]:.1f} | {d1} | {d2} | {cell(g, 'eigs_below_9.97')[0]} | {'yes' if max(v1, v2) < 100 else 'no'} | {cell(g, 'd,T=1000,gamma=1.0')[0]} | {cell(g, 'd,T=100000,gamma=1.0')[0]} |")
    md.append("")
    SEL = [("pooled_tree (REAL)", "pooled largest tree (real)"), None,
           ("tree + random pairs, 1n added", r"tree $+$ random pairs, $n$ added"), ("tree + random pairs, 4n added", r"\quad $4n$ added"), ("tree + random pairs, 8n added", r"\quad $8n$ added"),
           ("tree + random pairs, 10n added", r"\quad $10n$ added"), ("tree + random pairs, 16n added", r"\quad $16n$ added"),
           ("tree + same-lineage pairs, 10n added", r"tree $+$ same-lineage pairs, $10n$ added"), None,
           ("tree + sibling cliques, pair prob 1.0", r"tree $+$ sibling cliques, unit pair weight"), ("tree + sibling cliques, pair prob 1.0, pair weight 1/size", r"tree $+$ sibling cliques, pair weight $1/\text{size}$"), None,
           ("SBM, 5 blocks, mean degree 2", r"block model, 5 blocks, target degree 2"), ("SBM, 5 blocks, mean degree 24", r"\quad target degree 24"), ("SBM, 5 blocks, mean degree 32", r"\quad target degree 32"),
           ("SBM, 20 blocks, mean degree 2", r"block model, 20 blocks, target degree 2"), ("SBM, 20 blocks, mean degree 24", r"\quad target degree 24"), ("SBM, 20 blocks, mean degree 32", r"\quad target degree 32"),
           ("SBM, 100 blocks, mean degree 2", r"block model, 100 blocks, target degree 2"), ("SBM, 100 blocks, mean degree 24", r"\quad target degree 24"), ("SBM, 100 blocks, mean degree 32", r"\quad target degree 32"), ("SBM, 100 blocks, mean degree 48", r"\quad target degree 48"), None,
           ("kNN on attributes alone, k=10", r"$k$NN on attested attributes, $k = 10$"), ("kNN on attributes alone, k=20", r"\quad $k = 20$"), ("kNN on attributes alone, k=40", r"\quad $k = 40$"),
           ("tree + kNN on attributes, k=10", r"tree $+$ $k$NN, $k = 10$"), ("tree + kNN on attributes, k=20", r"\quad $k = 20$"), ("tree + kNN on attributes, k=40", r"\quad $k = 40$")]
    tex = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{Effective dimension $d$ of \citet{valko2014} at $T = 10^4$ ($\sqrt{T} = 100$). The first row is real data, the sibling-pooled largest tree ($n = 3{,}280$). Every other row is a hypothetical graph on the same nodes: the real tree with synthetic cross edges, a stochastic block model of the same size, or a $k$-nearest-neighbour graph on the nodes' attested attributes. Means over 5 seeds; the range over seeds is at most 22 units. Block models place $90\%$ of edges inside blocks; the mean degree shown is the realized one after removing duplicate pairs. The last column counts Laplacian eigenvalues below $B_T/99 - 1 = 9.97$; $d < 100$ at $\gamma = 1$ exactly when it is below 100.}",
           r"\label{tab:effdim-structure}", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
           r"graph & edges & mean degree & $d$, $\gamma = 0.01$ & $d$, $\gamma = 1$ & eigenvalues $< 9.97$ \\", r"\midrule"]
    for it in SEL:
        if it is None: tex.append(r"\addlinespace"); continue
        if it[0] not in G2: continue
        g = G2[it[0]]; m = lambda key: (g[key]["mean"] if isinstance(g[key], dict) else g[key])
        tex.append(f"{it[1]} & {f(m('edges'), 0)} & {m('mean_degree'):.1f} & {f(m('d,T=10000,gamma=0.01'), 0)} & {f(m('d,T=10000,gamma=1.0'), 0)} & {f(m('eigs_below_9.97'), 0)} \\\\")
    tex += [r"\midrule", r"$\sqrt{T}$ & & & 100 & 100 & \\", r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open("snippet_effdim.tex", "w").write("\n".join(tex) + "\n")
except FileNotFoundError: pass

# ---------- Part 3a
p3a = json.load(open("results_part3a_identifiability.json"))["results"]
md += ["### Table 3a. Random cohort families (SYNTHETIC, 20 seeds): share of agents identifiable by differencing, and RMSE of the least-norm estimate from T = 10^4 noisy releases (prior RMSE 0.289)", "",
       "| N | k | " + " | ".join(["partition"] + [f"J={x}N" for x in (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0)]) + " |", "|" + "---|" * 12]
for N in (30, 100, 300):
    for k in (3, 5, 10):
        for what in ("ident", "rmse"):
            cells = []
            for x in ("partition", 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0):
                r = p3a.get(f"N={N},k={k},J={x}")
                cells.append("" if r is None else (f"{r['frac_identifiable']:.3f}" if what == "ident" else f"{r['rmse_all_T=10000']['mean']:.3f}"))
            md.append(f"| {N} | {k} {'identifiable' if what == 'ident' else 'RMSE'} | " + " | ".join(cells) + " |")
md.append("")

# ---------- Part 3b
p3b = json.load(open("results_part3b_real_cells.json"))
md += ["### Table 3b. Natural release families in the pseudonymized node table (REAL DATA, counts only; every released cell has 5 or more users)", "",
       "| families | released cells | smallest cell | atoms | rank | smallest atom | atoms recoverable by differencing | users in them | smallest recoverable atom | users exactly identifiable | recoverable atoms of 2 to 4 users |", "|" + "---|" * 11]
for k, a in p3b["audits"].items():
    md.append(f"| {k} | {a['released_cells']} | {a['smallest_released_cell']} | {a['atoms']} | {a['rank']} | {a['smallest_atom']} | {a['atoms_recoverable_by_differencing']} | {a['users_in_recoverable_atoms']} | {a['smallest_recoverable_atom']} | {a['recoverable_atoms_of_size_1 (users exactly identifiable)']} | {a['recoverable_atoms_of_size_2_to_4']} |")
md.append("")

# ---------- Part 3c
R3 = {}
for fn in sorted(glob.glob("results_part3c_N*.json")): R3.update(json.load(open(fn))["results"])
if R3:
    TT = "100000"
    md += ["### Table 3c. Regret, slope and reconstruction at T = 10^5 (SYNTHETIC, 20 seeds; regret mean [2.5%, 97.5%] over seeds; RMSE of individual means, prior 0.289)", "",
           "| N | k | m | D | family | learner | regret | slope (5 horizons) | slope (10^4 to 10^5) | RMSE exposure-aware | RMSE release-only | RMSE release-only, top 10% | median abs err / gap | share never released |", "|" + "---|" * 14]
    for key, res in R3.items():
        N, k, m, D, fam = key.split(",")
        for l, v in res.items():
            if TT not in v: continue
            e = v[TT]; md.append(f"| {N[2:]} | {k[2:]} | {m[2:]} | {D[2:]} | {fam} | {l} | {e['regret']['mean']:.0f} [{e['regret']['q025']:.0f}, {e['regret']['q975']:.0f}] | {v['loglog_slope_all']} | {v['loglog_slope_last_decade']} | {e['rmse_exposure_aware']['mean']:.3f} | {e['rmse_release_only']['mean']:.3f} | {e['rmse_release_only_top10pct']['mean']:.3f} | {e['median_abs_err_over_gap_exposure_aware']} | {e['share_agents_never_released']} |")
    md.append("")
    # snippet: N = 100, k = 5
    tex = [r"\begin{table}[t]", r"\centering\small",
           r"\caption{Synthetic simulator, exposure model: $N = 100$ agents, cohorts of size $k = 5$, $T = 10^5$, 20 seeds. Published cohort sums and counts are refreshed every $m$ exposures and visible $D$ rounds later. Regret is the mean over seeds with $[2.5\%, 97.5\%]$ quantiles; slope is the log--log slope of mean regret over $T \in \{10^3, \dots, 10^5\}$. RMSE is the error on individual means of an observer who knows who was exposed (the learner) and of a third party who sees only the releases, for the full-rank overlapping family and for the partition; the prior alone gives $0.289$.}",
           r"\label{tab:leak}", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}llrrcccccc@{}}", r"\toprule",
           r" & & & & \multicolumn{2}{c}{regret} & & \multicolumn{3}{c}{RMSE of individual means} \\", r"\cmidrule(lr){5-6}\cmidrule(l){8-10}",
           r"learner & & $m$ & $D$ & overlap & partition & slope & exposed known & releases, overlap & releases, partition \\", r"\midrule"]
    for l, ln in (("ETC", "explore-then-commit"), ("UCB", "UCB"), ("UCB_hold", "UCB, one agent per refresh")):
        first = True
        for m in (1, 5, 20):
            for D in (0, 100):
                o = R3.get(f"N=100,k=5,m={m},D={D},overlap", {}).get(l); p = R3.get(f"N=100,k=5,m={m},D={D},partition", {}).get(l)
                if o is None or p is None or TT not in o: continue
                eo, ep = o[TT], p[TT]
                tex.append(f"{ln if first else ''} & & {m} & {D} & {f(eo['regret']['mean'], 0)} [{f(eo['regret']['q025'], 0)}, {f(eo['regret']['q975'], 0)}] & {f(ep['regret']['mean'], 0)} [{f(ep['regret']['q025'], 0)}, {f(ep['regret']['q975'], 0)}] & {o['loglog_slope_all']:.2f} / {p['loglog_slope_all']:.2f} & {eo['rmse_exposure_aware']['mean']:.3f} / {ep['rmse_exposure_aware']['mean']:.3f} & {eo['rmse_release_only']['mean']:.3f} & {ep['rmse_release_only']['mean']:.3f} \\\\"); first = False
        tex.append(r"\addlinespace")
    tex = tex[:-1] + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]; open("snippet_leak.tex", "w").write("\n".join(tex) + "\n")
    # figure: regret against release-only reconstruction error, points labelled (k, m, D)
    for Nf, fname in ((100, "fig_regret_vs_reconstruction.pdf"), (30, "fig_regret_vs_reconstruction_N30.pdf"), (300, "fig_regret_vs_reconstruction_N300.pdf")):
        keys = [k for k in R3 if k.startswith(f"N={Nf},")]
        if not keys: continue
        fig, axs = plt.subplots(1, 2, figsize=(12.5, 7.6), sharex=True)
        MK = {"ETC": ("s", "0.0"), "UCB": ("o", "0.45"), "UCB_hold": ("^", "0.7")}
        for ax, fam in zip(axs, ("overlap", "partition")):
            pts = []
            for key in keys:
                _, k, m, D, fm = key.split(",")
                if fm != fam: continue
                for l, v in R3[key].items():
                    if TT not in v: continue
                    x = v[TT]["regret"]["mean"]; y = v[TT]["rmse_release_only"]["mean"]
                    ax.scatter(x, y, marker=MK[l][0], s=22, facecolor=MK[l][1], edgecolor="k", linewidth=0.5, zorder=3)
                    pts.append((l, x, y, f"{k[2:]},{m[2:]},{D[2:]}"))
            # points that coincide are labelled by one stacked list next to the cluster
            ys = [p[2] for p in pts]; span = max(ys) - min(ys) + 1e-9; groups = {}
            for l, x, y, lab in pts: groups.setdefault((l, round(np.log10(x) / 0.09), round((y - min(ys)) / span / 0.035)), []).append((x, y, lab))
            for (l, _, _), g in groups.items():
                g.sort(key=lambda p: p[1]); gx = max(p[0] for p in g); gy = float(np.mean([p[1] for p in g]))
                for i, (x, y, lab) in enumerate(g):
                    ax.annotate(lab, (gx, gy), fontsize=4.2, xytext=(7, (i - (len(g) - 1) / 2) * 4.6), textcoords="offset points", va="center")
            ax.set_xscale("log"); ax.set_xlabel(r"regret at $T = 10^5$ (mean over 20 seeds)"); ax.grid(True, which="both", lw=0.3, color="0.85")
            ax.axhline(np.sqrt(1 / 12), ls="--", lw=0.7, color="k"); ax.text(0.02, np.sqrt(1 / 12) + 0.004, "prior only", transform=ax.get_yaxis_transform(), fontsize=7)
            ax.text(0.98, 0.02, f"{fam} family, N = {Nf}", transform=ax.transAxes, ha="right", fontsize=8)
        axs[0].set_ylabel("release-only third party: RMSE of individual means")
        from matplotlib.lines import Line2D
        axs[0].legend(handles=[Line2D([], [], marker=MK[l][0], ls="", markerfacecolor=MK[l][1], markeredgecolor="k", label=n) for l, n in (("ETC", "explore-then-commit"), ("UCB", "UCB"), ("UCB_hold", "UCB, one agent per refresh"))],
                      fontsize=7, loc="center right", title="labels: k, m, D", title_fontsize=7)
        fig.tight_layout(); fig.savefig(fname); plt.close(fig)
open("tables.md", "w").write(("\n".join(md) + "\n").replace("{,}", ",")); print("tables written;", len(R3), "part 3c configs")
