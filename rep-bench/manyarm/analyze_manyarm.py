"""Aggregation for the table with label tab:spectralmanyarm: reads out/runs/*.json written by manyarm.py in this
directory (the reference rows are its ref_* and spec_*_k50_none runs) and writes results_spectral_manyarm.json,
tables_spectral_manyarm.md and snippet_spectral_manyarm.tex. Worlds without runs give empty cells, so the synthetic
half can be built from the package alone. The cells are then compared with ../results/paper_tables/spectralmanyarm.csv
for every world that has runs, and the count and every difference are printed.

Run: python -I analyze_manyarm.py          (MA_OUT: the directory manyarm.py wrote to, default out)
"""
import os, json, glob, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, os.environ.get("MA_OUT", "out"))
DEST = os.environ.get("MA_DEST", HERE)            # where the result files go
LABEL = {"forest": "SIMULATION SEEDED BY REAL DATA", "playground": "SYNTHETIC"}
REF = {"ref_standing": "standing", "ref_thompson": "thompson", "ref_ucb": "ucb"}


def wilson(x, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = x / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def boot(v, B=2000, seed=1):
    v = np.asarray(v, float)
    if len(v) < 2:
        return [None, None]
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


runs = {}                                    # (kind, config) -> {seed: record}
st_extra = {}                                # standing alone on seeds 10 to 19 (forest), for pairing only
diag = []
for fn in sorted(glob.glob(os.path.join(OUT, "runs", "*.json"))):
    r = json.load(open(fn))
    if "ttt_top20" not in r:
        diag.append({k: v for k, v in r.items()})
        continue
    if r["horizon"] != 200:
        continue
    r["source"] = "manyarm/out/runs"
    r["config"] = REF.get(r["config"], r["config"])
    if r["config"] == "standing" and r["seed"] >= 10:
        st_extra[(r["kind"], r["seed"])] = r
        continue
    runs.setdefault((r["kind"], r["config"]), {})[r["seed"]] = r
if not runs:
    raise SystemExit("no runs in " + os.path.join(OUT, "runs") + ": run manyarm.py first")

cells = []
for (kind, cfg), d in sorted(runs.items()):
    seeds = sorted(d)
    st = dict(runs.get((kind, "standing"), {}))
    for (kd, sd), r in st_extra.items():
        if kd == kind and sd not in st:
            st[sd] = r
    R = [d[s] for s in seeds]
    n = len(R)
    ttt = [r["ttt_top20"] for r in R]
    hit = [t for t in ttt if t is not None]
    q = np.array([r["p_sum"] / r["n_sel"] for r in R])
    paired = [s for s in seeds if s in st]
    dq = np.array([d[s]["p_sum"] / d[s]["n_sel"] - st[s]["p_sum"] / st[s]["n_sel"] for s in paired]) if paired else np.array([np.nan])
    reg = np.array([r["regret"] / r["n_sel"] for r in R])
    ncs = np.array([r["nc_sel"] for r in R], float)
    c = dict(world=kind, label=LABEL[kind], config=cfg, n_seeds=n, seeds=seeds, shortlisted=len(hit),
             share=len(hit) / n, wilson95=wilson(len(hit), n),
             median_rounds=(float(np.median(hit)) if 2 * len(hit) >= n and hit else None),
             median_rounds_among_shortlisted=(float(np.median(hit)) if hit else None),
             mean_rounds_censored=float(np.mean([t if t is not None else 200 for t in ttt])),
             best_rank_end_median=float(np.median([r["best_rank_end"] for r in R])),
             newcomer_selections_mean=float(ncs.mean()), newcomer_selections_ci95=boot(ncs),
             newcomer_share_of_intent=float(np.mean([r["nc_sel"] / r["n_k"] for r in R])),
             quality=float(q.mean()), quality_ci95=boot(q),
             quality_minus_standing=float(dq.mean()), quality_minus_standing_ci95=boot(dq), n_paired=len(paired),
             regret_per_selection=float(reg.mean()), regret_per_selection_ci95=boot(reg),
             newcomer_share_of_regret=float(np.mean([r["nc_attr"] / r["regret"] for r in R])),
             source=R[0]["source"])
    if cfg.startswith("sub_"):
        c.update(newcomers_in_subset_mean=float(np.mean([r["n_new_in_subset"] for r in R])),
                 seeds_with_newcomer_in_subset=int(sum(r["n_new_in_subset"] > 0 for r in R)),
                 fresh_in_subset_mean=float(np.mean([r["n_fresh_in_subset"] for r in R])),
                 overflow_share=float(np.mean([r["overflow"] / max(r["overflow"] + r["sub_sel"], 1) for r in R])))
    if cfg.startswith("spec_"):
        v = [r.get("newcomer_feature_norm_median") for r in R]
        if all(x is not None for x in v):
            c.update(newcomer_feature_norm_median=float(np.median(v)),
                     top20_feature_norm_median=float(np.median([r["top20_feature_norm_median"] for r in R])))
        e = [r["eig_seconds"] for r in R if r.get("eig_seconds") is not None]
        if e:
            c.update(eig_seconds_mean=float(np.mean(e)), dim=R[0].get("dim"), tau=R[0].get("tau"),
                     n_active_nodes_mean=float(np.mean([r["n_active"] for r in R])),
                     run_seconds_mean=float(np.mean([r["seconds"] for r in R])))
    cells.append(c)

sizes = {}
for kind in ("forest", "playground"):
    rr = [r for (kd, cfg), d in runs.items() if kd == kind for r in d.values() if r.get("n_active")]
    if rr:
        bys = {r["seed"]: r for r in rr}
        sizes[kind] = dict(active_nodes_mean=float(np.mean([r["n_active"] for r in bys.values()])),
                           active_nodes_min=int(min(r["n_active"] for r in bys.values())),
                           active_nodes_max=int(max(r["n_active"] for r in bys.values())),
                           eligible_incumbents_mean=float(np.mean([r["n_elig_incumbents"] for r in bys.values()])),
                           eligible_incumbents_min=int(min(r["n_elig_incumbents"] for r in bys.values())),
                           eligible_incumbents_max=int(max(r["n_elig_incumbents"] for r in bys.values())),
                           fresh_eligible_mean=float(np.mean([r["n_fresh_elig"] for r in bys.values()])),
                           n_seeds=len(bys))
from math import lgamma, exp
incl = {}
for kind in ("forest", "playground"):
    bys = {r["seed"]: r["n_elig_incumbents"] for (kd, cfg), d in runs.items() if kd == kind for r in d.values() if r.get("n_active")}
    for S in (20, 50, 200):
        ps = []
        for N0 in bys.values():
            N = N0 + 10
            lc = lambda n, k: lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
            ps.append(1 - exp(lc(N - 10, S) - lc(N, S)))
        if ps:
            incl[f"{kind}_s{S}"] = dict(prob_any_newcomer_in_uniform_subset_mean=float(np.mean(ps)),
                                         min=float(min(ps)), max=float(max(ps)), n_seeds=len(ps))
json.dump(dict(design="psi = 1, X = inf, ten newcomers 0.05 above the best eligible incumbent, capacity cap, 200 rounds",
               labels=LABEL, intervals="Wilson 95% for shares; percentile bootstrap 95% over seeds (2,000 resamples) for means",
               worlds_with_runs=sorted({k for k, _ in runs}), graph_sizes=sizes, uniform_inclusion_probability=incl, cells=cells, diagnostics=diag),
          open(os.path.join(DEST, "results_spectral_manyarm.json"), "w"), indent=1)

# ---------- tables ----------
ROWS = [("standing", "standing alone"), ("thompson", "Thompson sampling"), ("ucb", "UCB"),
        ("spec_ucb_k50_none", "SpectralUCB, $k = 50$"), ("spec_ts_k50_none", "spectral Thompson, $k = 50$"),
        ("spec_ucb_k50_ind", "SpectralUCB, $k = 50$ + newcomer indicators"),
        ("spec_ts_k50_ind", "spectral Thompson, $k = 50$ + newcomer indicators"),
        ("spec_ucb_k50_shared", "SpectralUCB, $k = 50$ + shared coordinate"),
        ("spec_ts_k50_shared", "spectral Thompson, $k = 50$ + shared coordinate"),
        ("spec_ucb_k50_fresh", "SpectralUCB, $k = 50$ + fresh coordinate"),
        ("spec_ts_k50_fresh", "spectral Thompson, $k = 50$ + fresh coordinate"),
        ("spec_ucb_k200_none", "SpectralUCB, $k = 200$"), ("spec_ts_k200_none", "spectral Thompson, $k = 200$")]
for lr, ln in (("ts", "Thompson"), ("ucb", "UCB")):
    for var, vn in (("unif", "uniform"), ("new", "arrivals included")):
        for S in (20, 50, 200):
            ROWS.append((f"sub_{lr}_s{S}_{var}", f"subsample $s = {S}$, {vn}, {ln}"))
C = {(c["world"], c["config"]): c for c in cells}


def fmt_d(c):
    lo, hi = c["quality_minus_standing_ci95"]
    return f"{c['quality_minus_standing']:+.3f} [{lo:+.3f}, {hi:+.3f}]" if lo is not None else f"{c['quality_minus_standing']:+.3f}"


md = []
for kind, wn in (("forest", "Forest world (SIMULATION SEEDED BY REAL DATA)"), ("playground", "Synthetic graph (SYNTHETIC)")):
    md += [f"{wn}", "",
           "| policy | seeds | shortlisted | share [Wilson 95%] | median rounds | newcomer selections | newcomer share of intent | newcomers in subset (mean; seeds with any) | overflow share | quality | quality minus standing | regret per selection |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cfg, name in ROWS:
        c = C.get((kind, cfg))
        if c is None:
            continue
        w = c["wilson95"]
        sub = (f"{c['newcomers_in_subset_mean']:.1f}; {c['seeds_with_newcomer_in_subset']}" if "newcomers_in_subset_mean" in c else "")
        ov = f"{c['overflow_share']:.3f}" if "overflow_share" in c else ""
        mr = "none" if c["median_rounds"] is None else f"{c['median_rounds']:g}"
        md.append(f"| {name.replace('$', '')} | {c['n_seeds']} | {c['shortlisted']} | {c['share']:.2f} [{w[0]:.2f}, {w[1]:.2f}] | {mr} | "
                  f"{c['newcomer_selections_mean']:,.0f} | {c['newcomer_share_of_intent']:.3f} | {sub} | {ov} | {c['quality']:.3f} | {fmt_d(c)} | {c['regret_per_selection']:.3f} |")
    md.append("")
open(os.path.join(DEST, "tables_spectral_manyarm.md"), "w").write("\n".join(md))


def cell_tex(kind, cfg):
    c = C.get((kind, cfg))
    if c is None:
        return "-- & -- & --"
    w = c["wilson95"]
    mr = "--" if c["median_rounds"] is None else f"{c['median_rounds']:g}"
    dq = "0" if cfg == "standing" else f"${c['quality_minus_standing']:+.3f}$".replace("-", "-")
    return f"{c['shortlisted']}/{c['n_seeds']} [{w[0]:.2f}, {w[1]:.2f}] & {mr} & {dq}"


tex = [r"% Spectral repairs and subsample-then-explore baselines. Generated by manyarm/analyze_manyarm.py.",
       r"\begin{table}[tbp]", r"\centering\small",
       r"\caption{Repairs of the spectral learners and subsample-then-explore baselines in the design of "
       r"Table~\ref{tab:q3} ($\psi = 1$, newcomers stay fresh, 200 rounds after entry; seeds as given per cell). "
       r"Shortlisted: seeds in which a newcomer reaches standing rank 20, with the Wilson 95\% interval of the share. "
       r"Rounds: median round of doing so, given when at least half the seeds do. $\Delta$ quality: mean success "
       r"probability of all matches minus that of standing alone, paired by seed. Indicators: one extra coordinate per "
       r"newcomer, prior mean 0 and prior precision 1. Subsample: a fixed subset of $s$ providers per intent drawn at "
       r"entry, uniformly or with the ten arrivals always included, on which the UCB or Thompson sampling of "
       r"Table~\ref{tab:q3} runs; overflow beyond the subset's capacity is served by standing.}",
       r"\label{tab:spectralmanyarm}", r"\setlength{\tabcolsep}{3.2pt}",
       r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
       r" & \multicolumn{3}{c}{simulation seeded by real data} & \multicolumn{3}{c}{synthetic} \\",
       r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
       r"policy & shortlisted & rounds & $\Delta$ quality & shortlisted & rounds & $\Delta$ quality \\", r"\midrule"]
prev = None
for cfg, name in ROWS:
    if ("forest", cfg) not in C and ("playground", cfg) not in C:
        continue
    grp = cfg.split("_")[0] if cfg.startswith(("spec", "sub")) else "ref"
    if prev is not None and grp != prev:
        tex.append(r"\addlinespace")
    prev = grp
    tex.append(f"{name} & {cell_tex('forest', cfg)} & {cell_tex('playground', cfg)} \\\\")
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(DEST, "snippet_spectral_manyarm.tex"), "w").write("\n".join(tex) + "\n")
print("\n".join(md))
print(json.dumps(sizes, indent=1)); print(json.dumps(incl, indent=1))
for d_ in diag:
    print(d_)

# ---------- comparison with the paper's table, cell by cell, for the worlds that have runs ----------
PAPER = os.path.join(HERE, "..", "results", "paper_tables", "spectralmanyarm.csv")
if os.path.exists(PAPER):
    rows = list(csv.reader(open(PAPER)))[2:]
    plain = lambda s_: s_.replace("$", "").replace("--", "-").replace(" + ", " + ")
    by_name = {plain(name): cfg for cfg, name in ROWS}
    n = bad = 0
    for row in rows:
        cfg = by_name.get(row[0])
        if cfg is None:
            print("paper row not known here:", row[0]); bad += 1; continue
        for kind, cols in (("forest", row[1:4]), ("playground", row[4:7])):
            if not any(k == kind for k, _ in runs):
                continue
            mine = [x.strip() for x in cell_tex(kind, cfg).replace("$", "").replace("--", "-").split("&")]
            for a, b in zip(mine, cols):
                n += 1
                if a != b.strip():
                    bad += 1; print(f"DIFFERENT  {row[0]} | {kind}: here {a!r}, paper {b!r}")
    print(f"comparison with results/paper_tables/spectralmanyarm.csv: {n} cells compared, {bad} different "
          f"(worlds with runs: {sorted({k for k, _ in runs})})")
