"""Fresh-window analysis: aggregates out/runs/*.json (freshwindow.py) into the paper's Table `freshwindow`.

Standalone: the outputs of freshwindow.py are enough. Two other groups ran some of the same cells on seeds 0 to 9:
  ../lockin/out/parts/*_[AB].json     X = inf: standing, reserved slot, Thompson sampling   (lockin.py, parts A and B)
  ../core/out/raw_q3_strict.json      X = 5 at psi = 1: reserved slot 10%, Thompson sampling (q3_strict.py)
Both are optional. If present, every run made here is compared with the earlier run of the same cell and seed, and
an earlier run fills a seed not run here only when every compared run of that cell was identical. If absent, the
table is built from freshwindow.py's own runs. A table cell with no run at all stops the script with the
freshwindow.py tier that produces it.

Worlds: those of REP_BENCH_WORLDS (playground = synthetic, forest = simulation seeded by real data); unset: both.

Writes, next to this file:
  table_freshwindow.csv       exactly the cells the paper prints, in the layout of ../results/paper_tables/freshwindow.csv
  results_freshwindow.json    every statistic per configuration, the comparison with earlier runs and with the paper
  tables_freshwindow.md       longer tables (all X, pool diagnostics)
  snippet_freshwindow.tex     the LaTeX table
  fig_freshwindow.pdf         share of seeds shortlisting the best newcomer against the reserved share

Intervals: Wilson 95% for shares; percentile bootstrap over seeds (2,000 resamples, fixed generator) for means and
paired differences.

Run:  python -I analyze_freshwindow.py            (FW_OUT as for freshwindow.py if the runs are not in out/)
"""
import os, sys, csv, json, glob, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = os.path.join(HERE, "..", "core")
sys.path.insert(0, CORE)
import datapaths

OUT = os.path.join(HERE, os.environ.get("FW_OUT", "out"))
LOCKIN = os.path.join(HERE, "..", "lockin", "out", "parts")
Q3RAW = os.path.join(CORE, "out", "raw_q3_strict.json")
PAPER = os.path.join(HERE, "..", "results", "paper_tables", "freshwindow.csv")
LABEL = {"forest": "SIMULATION SEEDED BY REAL DATA", "playground": "SYNTHETIC"}
NAME = {"forest": "forest", "playground": "synthetic"}
HEAD = {"forest": "simulation seeded by real data", "playground": "synthetic"}
NB = 2000
OWN = "freshwindow"
# rows of the paper's table: (policy, eps, variant); columns X = 5 and X = inf
ROWS = [("standing", 0.0, "-"), ("reserve", 0.1, "-"), ("reserve", 0.2, "-"), ("perf", 0.1, "all"), ("perf", 0.2, "all"),
        ("perf", 0.1, "logged"), ("perf", 0.2, "logged"), ("thompson", 0.0, "-")]


def columns(pol):
    """Fresh windows the paper prints for a policy. Standing does not read the pool (one run, stored as X = inf);
    the retaining slot was not run at X = inf."""
    return ("inf",) if pol == "standing" else ("5",) if pol == "perf" else ("5", "inf")


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def boot(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [None, None, None]
    bs = rng.choice(x, size=(NB, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def load(worlds):
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        if r["kind"] not in worlds:
            continue
        r["source"] = OWN
        runs[(r["kind"], r["policy"], r["eps"], r["X"], r["variant"], r["seed"])] = r
    return runs


def earlier(worlds, horizon):
    """Runs of the same cells made by lockin.py and q3_strict.py (seeds 0 to 9), in this script's record format.
    Returns (runs, which inputs were found). Only runs of the same horizon as the runs made here are taken."""
    old = {}; found = dict(lockin_parts=0, q3_strict=False)
    for f in sorted(glob.glob(os.path.join(LOCKIN, "*_[AB].json"))):
        found["lockin_parts"] += 1
        with open(f) as fh:
            part = json.load(fh)
        for r in part:
            if r["head"] or r["delay"] or r["kind"] not in worlds or r["horizon"] != horizon:
                continue
            old[(r["kind"], r["policy"], r["eps"], "inf", "-", r["seed"])] = dict(
                kind=r["kind"], seed=r["seed"], policy=r["policy"], eps=r["eps"], X="inf", variant="-", horizon=r["horizon"],
                ttt_top20=r["ttt_top20"], best_rank_end=r["best_rank_end"], n_new_top20_end=r["n_new_top20_end"],
                n_sel=r["n_sel"], regret=r["regret"], p_sum=r["p_sum"], nc_attr=r["nc_attr"], nc_sel=r["nc_sel"],
                seconds=r["seconds"], source="lockin")
    if os.path.exists(Q3RAW):
        found["q3_strict"] = True
        with open(Q3RAW) as fh:
            raw = json.load(fh)
        hk = str(horizon)
        for r in raw["runs"]:
            if r["hscale"] != 1.0 or r["exit"] != 5 or r["policy"] not in ("reserve10", "thompson"):
                continue
            if r["kind"] not in worlds or hk not in r["ttt_top20"] or len(r["n_sel"]) != horizon:
                continue
            pol, eps = ("reserve", 0.1) if r["policy"] == "reserve10" else ("thompson", 0.0)
            old[(r["kind"], pol, eps, "5", "-", r["seed"])] = dict(
                kind=r["kind"], seed=r["seed"], policy=pol, eps=eps, X="5", variant="-", horizon=horizon,
                ttt_top20=r["ttt_top20"][hk], best_rank_end=r["best_rank_end"][hk],
                n_new_top20_end=int(round(10 * r["share_newcomers_top20_end"])),
                n_sel=int(sum(r["n_sel"])), regret=float(sum(r["regret"])), p_sum=float(sum(r["p_sum"])),
                nc_attr=float(sum(r["nc_attr"])), nc_sel=int(sum(r["nc_sel"])), seconds=r["seconds"], source="q3_strict")
    return old, found


def check_and_fill(runs, old):
    """Compare every run made here with the earlier run of the same configuration and seed; then take the earlier run
    for configuration-seed pairs not rerun here, only if every compared run of that configuration was identical."""
    agg = {}
    for key, r in old.items():
        m = runs.get(key)
        a = agg.setdefault(f"{key[0]}|{key[1]}|{key[2]:g}|X={key[3]}", dict(source=r["source"], compared=0, identical=0, seeds_compared=[], imported=0))
        if m is None:
            continue
        same = (m["ttt_top20"] == r["ttt_top20"] and m["n_sel"] == r["n_sel"] and m["nc_sel"] == r["nc_sel"]
                and m["best_rank_end"] == r["best_rank_end"]
                and abs(m["p_sum"] - r["p_sum"]) < 1e-6 * max(1.0, abs(r["p_sum"])) and abs(m["regret"] - r["regret"]) < 1e-6 * max(1.0, abs(r["regret"])))
        a["compared"] += 1; a["identical"] += int(same); a["seeds_compared"].append(key[5])
    mine = set(k[:5] for k in runs)
    for key, r in old.items():
        a = agg[f"{key[0]}|{key[1]}|{key[2]:g}|X={key[3]}"]
        if key in runs or key[:5] not in mine or key[5] > 9:
            continue
        if a["compared"] >= 1 and a["identical"] == a["compared"]:
            runs[key] = r; a["imported"] += 1
    for a in agg.values():
        a["seeds_compared"] = sorted(a["seeds_compared"])
    return {k: v for k, v in sorted(agg.items()) if v["compared"] or v["imported"]}


def cell_name(kind, pol, eps, X, var):
    return f"{NAME[kind]} world, {pol_name(dict(policy=pol, eps=eps, variant=var), paper=True)}, X = {X}"


def seed_ranges(s):
    s = sorted(s); out = []; a = b = s[0]
    for v in s[1:] + [None]:
        if v is not None and v == b + 1:
            b = v; continue
        out.append(str(a) if a == b else f"{a}..{b}")
        a = b = v
    return ", ".join(out)


def tier_hint(kind, pol, eps, X, var):
    """Which freshwindow.py tiers run a cell, and on which seeds (read from freshwindow.tiers())."""
    try:
        sys.path.insert(0, HERE)
        import freshwindow as fw
        hits = []
        for t, jobs in sorted(fw.tiers().items()):
            sd = [j[1] for j in jobs if (j[0], j[2], j[3], fw.xs(j[4]), j[5]) == (kind, pol, eps, X, var)]
            if sd:
                hits.append((t, sd))
    except Exception as e:  # the hint is a convenience; the missing cell is reported either way
        return f"see tiers() in freshwindow.py (could not read it: {type(e).__name__})", None
    if not hits:
        return "no tier of freshwindow.py runs this cell", None
    return "; ".join(f"FW_TIERS={t} (seeds {seed_ranges(sd)})" for t, sd in hits), hits[0][0]


def require(runs, worlds, horizon):
    """Every cell of the paper's table needs at least one run. Returns notes on cells with fewer seeds than the world's
    standing run; exits if a cell has none."""
    missing = []; notes = []
    for kind in worlds:
        allseeds = sorted(set(k[5] for k in runs if k[0] == kind))
        for pol, eps, var in ROWS:
            for X in columns(pol):
                have = sorted(k[5] for k in runs if k[:5] == (kind, pol, eps, X, var))
                if not have:
                    missing.append((kind, pol, eps, X, var))
                elif have != allseeds:
                    lack = [s for s in allseeds if s not in have]
                    notes.append(dict(cell=cell_name(kind, pol, eps, X, var), n_seeds=len(have), n_seeds_world=len(allseeds),
                                      seeds_missing=lack, produced_by=tier_hint(kind, pol, eps, X, var)[0]))
    if missing:
        L = [f"analyze_freshwindow.py: {len(missing)} cell(s) of the paper's table have no run in {os.path.relpath(OUT, HERE)}/runs/:"]
        first = {}
        for c in missing:
            hint, t = tier_hint(*c)
            L.append(f"  {cell_name(*c)}: {hint}")
            if t is not None:
                first.setdefault(c[0], set()).add(t)
        env_h = f" FW_HORIZON={horizon}" if horizon not in (None, 200) else ""
        env_o = f" FW_OUT={os.environ['FW_OUT']}" if os.environ.get("FW_OUT") else ""
        for kind, ts in first.items():
            L.append(f"Run, from this directory:  REP_BENCH_WORLDS={kind} NPROC=2 FW_TIERS={','.join(str(t) for t in sorted(ts))}{env_h}{env_o} python -I freshwindow.py")
        L.append("FW_SEEDS=0,1,... limits the seeds of the chosen tiers; FW_HORIZON sets the rounds after entry (200 in the paper) and "
                 "has to be the same for every run in one output directory. To analyse one world only, set REP_BENCH_WORLDS "
                 "(playground or forest). The outputs of lockin/ and core/ are optional and cannot replace a cell that has no run here.")
        raise SystemExit("\n".join(L))
    return notes


def pm_(R, key):
    v = [r[key] for r in R if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def summarise(runs):
    cfgs = sorted(set(k[:5] for k in runs), key=lambda c: (c[0], c[1] != "standing", c[1], c[3], c[2], c[4]))
    out = []
    for c in cfgs:
        kind = c[0]
        seeds = sorted(k[5] for k in runs if k[:5] == c)
        R = [runs[c + (s,)] for s in seeds]
        rng = np.random.default_rng(12345)
        n = len(R)
        ttt = [r["ttt_top20"] for r in R]
        hit = [t for t in ttt if t is not None]
        cens = np.array([t if t is not None else R[0]["horizon"] for t in ttt], float)
        q = np.array([r["p_sum"] / r["n_sel"] for r in R])
        reg = np.array([r["regret"] / r["n_sel"] for r in R])
        ncs = np.array([r["nc_attr"] / r["regret"] for r in R])
        ncsel = np.array([r["nc_sel"] for r in R], float)
        st = [(runs.get((kind, "standing", 0.0, "inf", "-", s))) for s in seeds]
        pair = [(r["p_sum"] / r["n_sel"] - b["p_sum"] / b["n_sel"]) for r, b in zip(R, st) if b is not None]
        d = dict(kind=kind, label=LABEL[kind], policy=c[1], eps=c[2], X=c[3], variant=c[4], n_seeds=n,
                 seeds=[int(seeds[0]), int(seeds[-1])], seeds_contiguous=bool(seeds == list(range(seeds[0], seeds[-1] + 1))),
                 shortlisted=len(hit), share=len(hit) / n, wilson95=wilson(len(hit), n),
                 median_rounds=(float(np.median(cens)) if len(hit) * 2 >= n and len(hit) else None),
                 median_rounds_among_hits=(float(np.median(hit)) if hit else None),
                 rounds_censored_mean=boot(cens, rng),
                 rounds_hits_sorted=sorted(hit),
                 newcomer_selections=boot(ncsel, rng), newcomer_selections_median=float(np.median(ncsel)),
                 quality=boot(q, rng), quality_minus_standing=(boot(pair, rng) if c[1] != "standing" else [0.0, 0.0, 0.0]),
                 n_paired=len(pair),
                 regret_per_selection=boot(reg, rng), newcomer_share_of_regret=boot(ncs, rng),
                 best_rank_end_mean=float(np.mean([r["best_rank_end"] for r in R])),
                 best_rank_end_median=float(np.median([r["best_rank_end"] for r in R])),
                 n_new_top20_end_mean=float(np.mean([r["n_new_top20_end"] for r in R])),
                 pool_size_mean=pm_(R, "pool_size_mean"),
                 pool_size_end=pm_(R, "pool_size_end"),
                 pool_new_mean=pm_(R, "pool_new_mean"),
                 pool_new_end=pm_(R, "pool_new_end"),
                 n_imported=sum(r.get("source") != OWN for r in R),
                 seconds_mean=float(np.mean([r["seconds"] for r in R if r.get("source") == OWN] or [float("nan")])))
        # the same statistics on seeds 0 to 9 only (comparison with lockin and the 10-seed tables of the paper)
        R10 = [runs[c + (s_,)] for s_ in seeds if s_ < 10]
        if len(R10) == 10:
            d["first10"] = dict(shortlisted=sum(r["ttt_top20"] is not None for r in R10),
                                quality=float(np.mean([r["p_sum"] / r["n_sel"] for r in R10])),
                                regret=float(np.mean([r["regret"] / r["n_sel"] for r in R10])),
                                best_rank_end_mean=float(np.mean([r["best_rank_end"] for r in R10])))
        out.append(d)
    return out


def ci(b, nd=4, sign=False):
    if b[0] is None:
        return "--"
    s = "+" if sign else ""
    return f"{b[0]:{s}.{nd}f} [{b[1]:{s}.{nd}f}, {b[2]:{s}.{nd}f}]"


def pol_name(d, tex=False, paper=False):
    e = f"{d['eps']:g}"
    if d["policy"] == "standing":
        return r"$\varepsilon = 0$ (standing)" if tex else "varepsilon = 0 (standing)" if paper else "eps 0 (standing)"
    if d["policy"] == "thompson":
        return "Thompson sampling" if tex or paper else "Thompson"
    if d["policy"] == "reserve":
        return rf"reserved slot, $\varepsilon = {e}$" if tex else f"reserved slot, varepsilon = {e}" if paper else f"reserve eps {e}"
    v = "" if d["variant"] == "all" else " (decile of logged)"
    return (rf"retaining slot{v}, $\varepsilon = {e}$" if tex else f"retaining slot{v}, varepsilon = {e}" if paper
            else f"retaining pool{v} eps {e}")


ORDER = {"standing": 0, "reserve": 1, "perf": 2, "thompson": 3}


def md_tables(S, horizon):
    L = []
    for kind in ("forest", "playground"):
        for X in ("5", "20", "inf"):
            rows = [d for d in S if d["kind"] == kind and (d["X"] == X or d["policy"] == "standing")]
            if len(rows) <= 1:
                continue
            rows.sort(key=lambda d: (ORDER[d["policy"]], d["variant"], d["eps"]))
            L.append(f"\n{NAME[kind]} world ({LABEL[kind]}), X = {X}\n")
            L.append(f"| policy | seeds | shortlisted | share [Wilson 95%] | median rounds | mean rounds, censored at {horizon} | newcomer selections | quality | quality minus standing | regret per selection | newcomer share of regret |")
            L.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for d in rows:
                w = d["wilson95"]
                L.append(f"| {pol_name(d)} | {d['n_seeds']} | {d['shortlisted']} | {d['share']:.2f} [{w[0]:.2f}, {w[1]:.2f}] | "
                         f"{'none' if d['median_rounds'] is None else format(d['median_rounds'], 'g')} | "
                         f"{d['rounds_censored_mean'][0]:.0f} [{d['rounds_censored_mean'][1]:.0f}, {d['rounds_censored_mean'][2]:.0f}] | "
                         f"{d['newcomer_selections'][0]:,.0f} [{d['newcomer_selections'][1]:,.0f}, {d['newcomer_selections'][2]:,.0f}] | "
                         f"{d['quality'][0]:.3f} | {'0' if d['policy'] == 'standing' else ci(d['quality_minus_standing'], 4, True)} | "
                         f"{d['regret_per_selection'][0]:.3f} | {d['newcomer_share_of_regret'][0]:.3f} |")
    L.append("\nPool diagnostics (newcomers' intent; means over the seeds run here)\n")
    L.append(f"| world | policy | X | seeds | pool size, mean over rounds | pool size, round {horizon} | newcomers in pool, mean | newcomers in pool, round {horizon} | best newcomer rank at round {horizon}, mean / median | newcomers in top 20 at round {horizon} |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for d in sorted(S, key=lambda d: (d["kind"], ORDER[d["policy"]], d["X"], d["variant"], d["eps"])):
        g = lambda v: "n/a" if v is None else f"{v:,.1f}"
        L.append(f"| {NAME[d['kind']]} | {pol_name(d)} | {'any' if d['policy'] == 'standing' else d['X']} | {d['n_seeds']} | {g(d['pool_size_mean'])} | {g(d['pool_size_end'])} | "
                 f"{g(d['pool_new_mean'])} | {g(d['pool_new_end'])} | {d['best_rank_end_mean']:,.0f} / {d['best_rank_end_median']:,.0f} | {d['n_new_top20_end_mean']:.2f} |")
    return "\n".join(L)


def get(S, kind, pol, eps, X, var):
    for d in S:
        if (d["kind"], d["policy"], d["eps"], d["variant"]) == (kind, pol, eps, var) and (d["X"] == X or pol == "standing"):
            return d
    return None


def cells(d, tex=False):
    """The three printed cells of one configuration: shortlisted with Wilson interval, median rounds, quality difference."""
    dash = "--" if tex else "-"
    if d is None:
        return [dash, dash, dash]
    w = d["wilson95"]
    a = f"{d['shortlisted']}/{d['n_seeds']} [{w[0]:.2f}, {w[1]:.2f}]"
    b = dash if d["median_rounds"] is None else f"{d['median_rounds']:g}"
    if d["policy"] == "standing":
        c = "0"
    else:
        q = d["quality_minus_standing"]
        c = f"${q[0]:+.3f}$ $[{q[1]:+.3f}, {q[2]:+.3f}]$" if tex else f"{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]"
    return [a, b, c]


def paper_table(S, worlds):
    """Rows of the paper's table for the worlds analysed, as the strings the paper prints."""
    T = [["", "X = 5", "", "", "X = inf", "", ""],
         ["policy", "shortlisted", "rounds", "Delta quality", "shortlisted", "rounds", "Delta quality"]]
    for kind in ("forest", "playground"):
        if kind not in worlds:
            continue
        T.append([HEAD[kind]] + [""] * 6)
        for pol, eps, var in ROWS:
            a = get(S, kind, pol, eps, "5", var); b = get(S, kind, pol, eps, "inf", var)
            T.append([pol_name(a or b, paper=True)] + cells(a) + cells(b))
    return T


def compare_paper(T, worlds, horizon):
    """Cell-by-cell comparison of the table with ../results/paper_tables/freshwindow.csv (the paper's printed cells)."""
    if not os.path.exists(PAPER):
        return dict(status="not compared: ../results/paper_tables/freshwindow.csv not found")
    if horizon != 200:
        return dict(status=f"not compared: horizon {horizon}, the paper uses 200")
    with open(PAPER, newline="") as f:
        P = list(csv.reader(f))

    def sections(rows):
        out = {}; cur = None
        for r in rows:
            if r and r[0] in HEAD.values():
                cur = r[0]; out[cur] = {}
            elif cur is not None and r:
                out[cur][r[0]] = r[1:]
        return out
    sp, st = sections(P), sections(T)
    cols = ["X = 5 shortlisted", "X = 5 rounds", "X = 5 Delta quality", "X = inf shortlisted", "X = inf rounds", "X = inf Delta quality"]
    n = 0; diff = []
    for kind in worlds:
        h = HEAD[kind]
        for row, mine in st.get(h, {}).items():
            theirs = sp.get(h, {}).get(row)
            for j, c in enumerate(cols):
                n += 1
                if theirs is None or j >= len(theirs) or theirs[j] != mine[j]:
                    diff.append(dict(world=h, row=row, column=c, here=mine[j], paper=(None if theirs is None or j >= len(theirs) else theirs[j])))
        for row in sp.get(h, {}):
            if row not in st.get(h, {}):
                diff.append(dict(world=h, row=row, column="(row)", here=None, paper="printed"))
    return dict(status="compared", cells=n, identical=n - len([d for d in diff if d["column"] != "(row)"]), differences=diff)


def tex_table(S):
    rowspec = [("standing", 0.0, "-")] + [("reserve", e, "-") for e in (0.05, 0.1, 0.2, 0.3)] + \
              [("perf", 0.1, "all"), ("perf", 0.2, "all"), ("perf", 0.1, "logged"), ("perf", 0.2, "logged"), ("thompson", 0.0, "-")]
    L = ["% snippet_freshwindow.tex: generated by analyze_freshwindow.py from results_freshwindow.json. Do not edit by hand.",
         r"\begin{table}[t]", r"\centering\footnotesize",
         r"\caption{Newcomer discovery by fresh window $X$ (interactions after which a newcomer leaves the fresh pool; "
         r"incumbents leave after five) in the design of Table~\ref{tab:lockin} ($\psi = 1$, 200 rounds after entry). "
         r"Shortlisted: seeds in which the best newcomer reaches standing rank 20, of the seeds run, with the Wilson 95\% "
         r"interval of the share. Rounds: median round of doing so, given when at least half the seeds do. "
         r"$\Delta$ quality: matching quality minus standing alone, paired by seed, with a 95\% bootstrap interval. "
         r"Retaining slot: a reserved slot whose pool also keeps providers whose posterior mean success "
         r"(own logged outcomes, Beta$(1,1)$ prior) is in the top decile of the intent, taken over all eligible providers or, in the rows marked so, over those with a logged outcome; at $X = \infty$ no newcomer leaves the "
         r"pool, so it was not run there. Standing alone does not read the fresh pool.}",
         r"\label{tab:freshwindow}", r"\setlength{\tabcolsep}{3.0pt}",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{$X = 5$} & \multicolumn{3}{c}{$X = \infty$} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"policy & shortlisted & rounds & $\Delta$ quality & shortlisted & rounds & $\Delta$ quality \\"]
    for kind, head in (("forest", r"\emph{simulation seeded by real data}"), ("playground", r"\emph{synthetic}")):
        if not any(d["kind"] == kind for d in S):
            continue
        L.append(r"\midrule")
        L.append(rf"\multicolumn{{7}}{{@{{}}l}}{{{head}}} \\")
        for pol, eps, var in rowspec:
            a = get(S, kind, pol, eps, "5", var); b = get(S, kind, pol, eps, "inf", var)
            if a is None and b is None:
                continue
            L.append(" & ".join([pol_name(a or b, tex=True)] + cells(a, tex=True) + cells(b, tex=True)) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(L)


def figure(S, horizon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True); fig.subplots_adjust(wspace=0.08)
    sty = {"5": dict(color="black", ls="-", marker="o"), "20": dict(color="0.45", ls="--", marker="s"),
           "inf": dict(color="0.65", ls="-.", marker="^")}
    off = {"5": -0.004, "20": 0.0, "inf": 0.004}
    xt = 0.37
    for ax, kind in zip(axs, ("forest", "playground")):
        st = [d for d in S if d["kind"] == kind and d["policy"] == "standing"]
        for X in ("5", "20", "inf"):
            rows = sorted([d for d in S if d["kind"] == kind and d["policy"] == "reserve" and d["X"] == X], key=lambda d: d["eps"])
            rows = st + rows
            if len(rows) <= 1:
                continue
            x = np.array([d["eps"] for d in rows]) + off[X]
            y = np.array([d["share"] for d in rows])
            lo = np.array([d["wilson95"][0] for d in rows]); hi = np.array([d["wilson95"][1] for d in rows])
            ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], capsize=2, lw=1.1, ms=4, mfc="white" if X != "5" else "black",
                        label=f"reserved slot, X = {'∞' if X == 'inf' else X}", **sty[X])
            ts = [d for d in S if d["kind"] == kind and d["policy"] == "thompson" and d["X"] == X]
            if ts:
                d = ts[0]; w = d["wilson95"]
                ax.errorbar([xt + 3 * off[X]], [d["share"]], yerr=[[max(d["share"] - w[0], 0)], [max(w[1] - d["share"], 0)]], capsize=2, lw=1.1, ms=4,
                            color=sty[X]["color"], marker=sty[X]["marker"], mfc="white" if X != "5" else "black", ls="none")
        for var, mk, lab in (("all", "D", "retaining slot, X = 5"), ("logged", "x", "retaining slot (decile of logged), X = 5")):
            rows = sorted([d for d in S if d["kind"] == kind and d["policy"] == "perf" and d["X"] == "5" and d["variant"] == var],
                          key=lambda d: d["eps"])
            if rows:
                x = np.array([d["eps"] for d in rows]) + 0.008 * (1 if var == "all" else 1.8)
                y = np.array([d["share"] for d in rows])
                lo = np.array([d["wilson95"][0] for d in rows]); hi = np.array([d["wilson95"][1] for d in rows])
                ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], capsize=2, lw=1.1, ms=4.5, color="0.25", ls=":", marker=mk, mfc="0.25", label=lab)
        ax.axvline(0.335, color="0.8", lw=0.6)
        ax.set_xticks([0, 0.05, 0.1, 0.2, 0.3, xt]); ax.set_xticklabels(["0", "0.05", "0.1", "0.2", "0.3", "Thompson"])
        ax.set_xlabel("reserved share ε of selections"); ax.set_ylim(-0.03, 1.03)
        ax.set_title(HEAD[kind] + ("" if st else " (not run)"), fontsize=8)
    axs[0].set_ylabel(f"share of seeds shortlisting the best newcomer\nwithin {horizon} rounds (Wilson 95%)")
    hl = [ax.get_legend_handles_labels() for ax in axs]
    h, l = max(hl, key=lambda t: len(t[0]))
    if h:
        axs[1].legend(h, l, frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(os.path.join(HERE, "fig_freshwindow.pdf"), bbox_inches="tight",
                metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    worlds = datapaths.worlds()
    runs = load(worlds)
    n_own = len(runs)
    rel = os.path.relpath(OUT, HERE)
    hs = sorted(set(r["horizon"] for r in runs.values()))
    if len(hs) > 1:
        raise SystemExit(f"analyze_freshwindow.py: {rel}/runs/ mixes horizons {hs}. freshwindow.py skips finished jobs, so runs made "
                         "with different FW_HORIZON ended up in one directory. Use one FW_HORIZON per output directory (FW_OUT).")
    horizon = hs[0] if hs else None
    old, found = earlier(worlds, horizon) if runs else ({}, dict(lockin_parts=0, q3_strict=False))
    chk = check_and_fill(runs, old)
    notes = require(runs, worlds, horizon)
    S = summarise(runs)
    T = paper_table(S, worlds)
    cmp_ = compare_paper(T, worlds, horizon)
    res = dict(note="Fresh window. forest = SIMULATION SEEDED BY REAL DATA, playground = SYNTHETIC. No REAL DATA number. "
                    "Intervals: Wilson 95% for shares, percentile bootstrap over seeds (2000 resamples) for means and paired differences.",
               worlds=worlds, horizon=horizon, n_runs_own=n_own, n_runs_imported=len(runs) - n_own,
               optional_inputs=dict(lockin_part_files=found["lockin_parts"], core_raw_q3_strict=found["q3_strict"]),
               reproduction=chk, incomplete_cells=notes, paper_table=T, paper_comparison=cmp_, configs=S)
    with open(os.path.join(HERE, "results_freshwindow.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(HERE, "table_freshwindow.csv"), "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(T)
    with open(os.path.join(HERE, "tables_freshwindow.md"), "w") as f:
        f.write(md_tables(S, horizon) + "\n")
    with open(os.path.join(HERE, "snippet_freshwindow.tex"), "w") as f:
        f.write(tex_table(S))
    figure(S, horizon)
    print("worlds", ", ".join(worlds), "| horizon", horizon, "| runs made here", n_own, "| imported from lockin/ and core/", len(runs) - n_own)
    print("optional inputs:", f"lockin/out/parts ({found['lockin_parts']} files)," if found["lockin_parts"] else "lockin/out/parts absent,",
          "core/out/raw_q3_strict.json present" if found["q3_strict"] else "core/out/raw_q3_strict.json absent",
          "" if (found["lockin_parts"] or found["q3_strict"]) else "-> table built from freshwindow.py's own runs")
    if chk:
        print("comparison with the earlier runs of the same cells (run by run)")
        for k, v in chk.items():
            print("  ", k, v)
    for nt in notes:
        print(f"note: {nt['cell']}: {nt['n_seeds']} of {nt['n_seeds_world']} seeds (missing {seed_ranges(nt['seeds_missing'])}); produced by {nt['produced_by']}")
    print(md_tables(S, horizon))
    print("\ndiagnostics (pool, seeds 0-9 subset)")
    for d in S:
        print(d["kind"], pol_name(d), "X", d["X"], "n", d["n_seeds"], "pool mean/end", d["pool_size_mean"], d["pool_size_end"],
              "newcomers in pool mean/end", d["pool_new_mean"], d["pool_new_end"], "rank end mean", round(d["best_rank_end_mean"]),
              "new in top20", d["n_new_top20_end_mean"], "first10", d.get("first10"), "sec", round(d["seconds_mean"]))
    print("\npaper table (table_freshwindow.csv)")
    for r in T:
        print("  " + " | ".join(r))
    if cmp_["status"] != "compared":
        print("comparison with the paper:", cmp_["status"])
    else:
        print(f"comparison with ../results/paper_tables/freshwindow.csv: {cmp_['identical']} of {cmp_['cells']} cells identical")
        for d in cmp_["differences"]:
            print(f"  differs: {d['world']} | {d['row']} | {d['column']}: here {d['here']!r}, paper {d['paper']!r}")
