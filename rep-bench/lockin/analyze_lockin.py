"""Aggregate out/parts/*.json (lockin.py) into results_lockin.json, the figures (PDF) and snippet_lockin.tex.

Mean and 95% percentile-bootstrap interval over seeds (2,000 resamples, fixed generator). Rounds to the shortlist are
censored at the horizon; a median is reported only when at least half the seeds are uncensored. Lock-in and
selective-labels measures are for the newcomers' intent ("k"); the mean over all eight intents is kept under "all".

Run: python analyze_lockin.py
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
LF = "SIMULATION SEEDED BY REAL DATA"; LS = "SYNTHETIC"
WORLDS = ("forest", "playground")
WNAME = {"forest": "Forest world (simulation seeded by real data)", "playground": "Synthetic graph"}
NB = 2000


def boot(x):
    x = np.asarray([np.nan if v is None else v for v in x], float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(0)
    bs = rng.choice(x, size=(NB, len(x))).mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(len(x)))


def band(M):
    M = np.array([[np.nan if v is None else v for v in row] for row in M], float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, M.shape[0], size=(NB, M.shape[0]))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bs = np.nanmean(M[idx], axis=1)
        return dict(mean=np.nanmean(M, 0).tolist(), lo=np.nanpercentile(bs, 2.5, axis=0).tolist(),
                    hi=np.nanpercentile(bs, 97.5, axis=0).tolist())


def nm(v):
    a = np.array([np.nan if x is None else x for x in v], float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def label(pol, eps):
    return "standing" if pol == "standing" else ("thompson" if pol == "thompson" else f"reserve_{eps:g}")


def load_runs():
    runs = []
    for fn in sorted(glob.glob(os.path.join(OUT, "parts", "*.json"))):
        with open(fn) as f:
            runs += json.load(f)
    return runs


def main_row(g):
    """g: runs of one (world, policy, eps, delay), head False, sorted by seed."""
    H = g[0]["horizon"]
    ttt = [r["ttt_top20"] for r in g]
    hit = [t for t in ttt if t is not None]
    x = np.array([np.inf if t is None else t for t in ttt], float)
    med = float(np.median(x)) if np.isfinite(np.median(x)) else None
    row = dict(policy=g[0]["policy"], eps=g[0]["eps"], delay=g[0]["delay"], n_seeds=len(g), seeds=[r["seed"] for r in g],
               seeds_shortlisted=len(hit), share_censored=1 - len(hit) / len(g), median_rounds_shortlist=med,
               rounds_shortlist=sorted(hit), ttt_per_seed=ttt,
               mean_rounds_censored=boot([H if t is None else t for t in ttt]),
               best_rank_end=boot([r["best_rank_end"] for r in g]),
               matching_quality=boot([r["p_sum"] / r["n_sel"] for r in g]),
               per_seed_quality=[r["p_sum"] / r["n_sel"] for r in g],
               per_seed_regret=[r["regret"] / r["n_sel"] for r in g],
               regret_per_selection=boot([r["regret"] / r["n_sel"] for r in g]),
               newcomer_selections=boot([r["nc_sel"] for r in g]),
               newcomer_share_k=boot([r["nc_sel"] / max(r["n_k"], 1) for r in g]),
               nc_attr_share=boot([r["nc_attr"] / r["regret"] if r["regret"] > 0 else np.nan for r in g]))
    for scope in ("k", "all"):
        S = "series_" + scope; C = "ck_" + scope; F = "final_" + scope
        d = dict(
            top20_share=boot([nm(r[S]["share20"]) for r in g]),
            top20_share_first10=boot([nm(r[S]["share20"][:10]) for r in g]),
            top20_share_last10=boot([nm(r[S]["share20"][-10:]) for r in g]),
            gini_end=boot([r[C]["gini"][-1] for r in g]),
            distinct_end=boot([r[C]["distinct"][-1] for r in g]),
            n_elig=boot([r[C]["n_elig"][-1] for r in g]),
            providers_per_round=boot([nm(r[S]["n_sel_prov"]) for r in g]),
            turnover_entry_end=boot([r[F]["turn_1_H"] for r in g]),
            turnover_r10_end=boot([r[F]["turn_10_H"] for r in g]),
            n_ever_top20=boot([r[F]["n_ever20"] for r in g]),
            q_top20_entry=boot([r[F]["q_mean_top20_entry"] for r in g]),
            q_top20_end=boot([r[F]["q_mean_top20_end"] for r in g]),
            spearman_true_start=boot([r[S]["sp_true"][0] for r in g]),
            spearman_true_end=boot([r[S]["sp_true"][-1] for r in g]),
            spearman_true_change=boot([r[S]["sp_true"][-1] - r[S]["sp_true"][0] for r in g]),
            n_better=boot([r[F]["n_better"] for r in g]),
            n_better_never=boot([r[F]["n_better_never"] for r in g]),
            n_better_never_incl_warmup=boot([r[F]["n_better_never_all"] for r in g]),
            share_better_never=boot([r[F]["n_better_never"] / r[F]["n_better"] if r[F]["n_better"] else np.nan for r in g]),
            q_median_top20_incumbent=boot([r[F]["q_med_top20"] for r in g]),
            # selective labels, at the last checkpoint
            n_logged1=boot([r[C]["n_log1"][-1] for r in g]), n_logged5=boot([r[C]["n_log5"][-1] for r in g]),
            sp_logged1=boot([r[C]["sp_log1"][-1] for r in g]), sp_logged5=boot([r[C]["sp_log5"][-1] for r in g]),
            sp_true_on_logged1=boot([r[C]["sp_true_log1"][-1] for r in g]),
            sp_true_on_logged5=boot([r[C]["sp_true_log5"][-1] for r in g]),
            bias_sp_logged1=boot([(r[C]["sp_log1"][-1] if r[C]["sp_log1"][-1] is not None else np.nan) - r[S]["sp_true"][-1] for r in g]),
            bias_sp_logged5=boot([(r[C]["sp_log5"][-1] if r[C]["sp_log5"][-1] is not None else np.nan) - r[S]["sp_true"][-1] for r in g]),
            auc_true=boot([nm(r[S]["auc_true"]) for r in g]),
            auc_logged_round=boot([nm(r[S]["auc_log"]) for r in g]),
            auc_logged_cum_end=boot([r[C]["auc_log_cum"][-1] for r in g]),
            bias_auc_round=boot([nm(r[S]["auc_log"]) - nm(r[S]["auc_true"]) for r in g]),
            bias_auc_cum=boot([(r[C]["auc_log_cum"][-1] if r[C]["auc_log_cum"][-1] is not None else np.nan) - r[S]["auc_true"][-1] for r in g]),
            logged_success_rate=boot([r[C]["rate_log"][-1] for r in g]),
            q_mean_logged=boot([r[C]["q_log"][-1] for r in g]), q_mean_eligible=boot([r[C]["q_all"][-1] for r in g]),
            curves=dict(top20_share=band([r[S]["share20"] for r in g]), spearman_true=band([r[S]["sp_true"] for r in g]),
                        auc_true=band([r[S]["auc_true"] for r in g]), auc_logged=band([r[S]["auc_log"] for r in g]),
                        gini=band([r[C]["gini"] for r in g]), distinct=band([r[C]["distinct"] for r in g]),
                        sp_logged1=band([r[C]["sp_log1"] for r in g]), n_logged1=band([r[C]["n_log1"] for r in g])))
        row[scope] = d
    row["checkpoints"] = g[0]["checkpoints"]
    row["never_better_all_intents_sum"] = boot([r["final_sum"]["n_better_never"] for r in g])
    row["better_all_intents_sum"] = boot([r["final_sum"]["n_better"] for r in g])
    # cumulative share of seeds that have shortlisted the best newcomer by round t
    row["discovery_curve"] = [float(np.mean([(t is not None and t <= c) for t in ttt])) for c in range(1, H + 1)]
    return row


def head_rows(g):
    """g: head-start runs of one (world, policy)."""
    lev = g[0]["head"]["levels"]; rounds = g[0]["head"]["rounds"]
    g = [r for r in g if r["head"]["info"]["n"] > 0]
    out = dict(policy=g[0]["policy"], eps=g[0]["eps"], levels=lev, rounds=rounds, n_seeds=len(g),
               n_per_level_total=[int(sum(r["head"]["n_per_level"][l] for r in g)) for l in range(len(lev))],
               band_size=boot([r["head"]["info"]["band_size"] for r in g]),
               band_center=boot([r["head"]["info"]["band_center"] for r in g]),
               q_sd_in_group=boot([r["head"]["info"]["q_sd"] for r in g]),
               hist_median_before=boot([r["head"]["info"]["hist0_median"] for r in g]))
    P = np.array([[[r["head"]["in_top20"][i][l] / r["head"]["n_per_level"][l] for l in range(len(lev))]
                   for i in range(len(rounds))] for r in g])               # seeds x rounds x levels
    out["p_top20"] = {str(rounds[i]): [boot(P[:, i, l]) for l in range(len(lev))] for i in range(len(rounds))}
    out["effect_max_vs_zero_end"] = boot(P[:, -1, -1] - P[:, -1, 0])
    out["effect_max_vs_zero_round1"] = boot(P[:, 0, -1] - P[:, 0, 0])
    # slope of P(top 20 at the end) per 100 head-start interactions, least squares within seed
    hx = np.array(lev, float) / 100
    out["slope_per_100_end"] = boot([np.polyfit(hx, P[s, -1], 1)[0] for s in range(len(g))])
    out["sel_mean"] = [boot([r["head"]["sel_mean"][l] for r in g]) for l in range(len(lev))]
    out["sel_any_share"] = [boot([r["head"]["sel_any"][l] / r["head"]["n_per_level"][l] for r in g]) for l in range(len(lev))]
    out["rank_after_treatment_median"] = [boot([r["head"]["info"]["rank_after"][l] for r in g]) for l in range(len(lev))]
    out["rank_before_treatment_median"] = [boot([r["head"]["info"]["rank_before"][l] for r in g]) for l in range(len(lev))]
    out["rank_end_median"] = [boot([r["head"]["rank_end_median"][l] for r in g]) for l in range(len(lev))]
    out["mass_mean"] = [boot([r["head"]["info"]["mass_mean"][l] for r in g]) for l in range(len(lev))]
    # persistence: of the group members in the top 20 right after treatment, the share still there at the end is
    # not identifiable from counts alone; report counts at both times instead
    out["count_top20_round1"] = [int(sum(r["head"]["in_top20"][0][l] for r in g)) for l in range(len(lev))]
    out["count_top20_end"] = [int(sum(r["head"]["in_top20"][-1][l] for r in g)) for l in range(len(lev))]
    return out


def aggregate():
    runs = load_runs()
    res = dict(
        settings="See lockin.py docstring. Design of q3_strict.py (tab:q3) at history scale psi = 1, newcomers stay fresh "
                 "(X = inf): ten newcomers 0.05 above the best eligible incumbent, capacity cap per provider per intent "
                 "per round (forest 25, synthetic 9), regret against the capacity-capped oracle over all intents, 200 "
                 "rounds after entry. Lock-in and selective-labels measures under 'k' are for the newcomers' intent, "
                 "under 'all' the mean over the eight intents. Intervals: 95% percentile bootstrap over seeds.",
        labels=dict(forest=LF, playground=LS), n_runs=len(runs))
    for kind in WORLDS:
        R = [r for r in runs if r["kind"] == kind]
        if not R:
            continue
        w = dict(label=LF if kind == "forest" else LS, main=[], delay=[], head=[])
        keys = sorted({(r["policy"], r["eps"], r["delay"], r["head"] is not False and r["head"] is not None and r["head"] != False)
                       for r in R}, key=lambda z: (z[3], z[0] == "thompson", z[1], z[2]))
        for pol, eps, delay, head in keys:
            g = sorted([r for r in R if r["policy"] == pol and r["eps"] == eps and r["delay"] == delay
                        and bool(r["head"]) == head], key=lambda r: r["seed"])
            if head:
                w["head"].append(head_rows(g))
            else:
                row = main_row(g); row["name"] = label(pol, eps)
                (w["main"] if delay == 0 else w["delay"]).append(row)
        ref = next((x for x in w["main"] if x["name"] == "standing"), None)
        for row in w["main"] + w["delay"]:
            if ref is not None and row["seeds"] == ref["seeds"]:   # paired by seed against standing only
                row["quality_minus_standing"] = boot(np.array(row["per_seed_quality"]) - np.array(ref["per_seed_quality"]))
                row["regret_minus_standing"] = boot(np.array(row["per_seed_regret"]) - np.array(ref["per_seed_regret"]))
        for row in w["delay"]:      # the D = 0 run restricted to the seeds of the delayed run (paired comparison)
            base = next((x for x in w["main"] if x["name"] == row["name"]), None)
            if base is not None:
                ix = [i for i, sd in enumerate(base["seeds"]) if sd in row["seeds"]]
                tt = [base["ttt_per_seed"][i] for i in ix]
                row["d0_same_seeds"] = dict(seeds=[base["seeds"][i] for i in ix], ttt=tt,
                                            seeds_shortlisted=int(sum(t is not None for t in tt)),
                                            quality=float(np.mean([base["per_seed_quality"][i] for i in ix])),
                                            regret=float(np.mean([base["per_seed_regret"][i] for i in ix])))
                if len(ix) == len(row["seeds"]):
                    H_ = len(row["discovery_curve"])
                    a = np.array([H_ if t is None else t for t in row["ttt_per_seed"]], float)
                    b = np.array([H_ if t is None else t for t in tt], float)
                    row["rounds_minus_d0"] = boot(a - b)
                    row["quality_minus_d0"] = boot(np.array(row["per_seed_quality"]) - np.array([base["per_seed_quality"][i] for i in ix]))
        d0 = [r for r in R if not r["head"] and r["delay"] == 0 and r["policy"] == "standing"]
        if d0:
            w["entry"] = {key: boot([r[key] for r in d0]) for key in
                          ("b_max", "q_new", "n_elig_incumbents", "n_fresh_pool", "top20_hist_median", "top20_q_median",
                           "n_incumbents_better_than_top20_median")}
        w["cpu_seconds"] = float(sum(r["seconds"] for r in R))
        res[kind] = w
    rt = os.path.join(OUT, "runtime.json")
    if os.path.exists(rt):
        res["runtime"] = [json.loads(l) for l in open(rt) if l.strip()]
    with open(os.path.join(HERE, "results_lockin.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("ok results_lockin.json", len(runs), "runs")
    return res


# ---------------- figures ----------------
STY = {"standing": dict(color="#000000", ls="-", marker="o"), "reserve_0.02": dict(color="#555555", ls="--", marker="s"),
       "reserve_0.1": dict(color="#777777", ls="-.", marker="^"), "reserve_0.2": dict(color="#999999", ls=":", marker="D"),
       "thompson": dict(color="#b0b0b0", ls="-", marker="x")}
LAB = {"standing": "standing only", "reserve_0.01": r"reserved slot $\varepsilon=0.01$", "reserve_0.02": r"reserved slot $\varepsilon=0.02$",
       "reserve_0.05": r"reserved slot $\varepsilon=0.05$", "reserve_0.1": r"reserved slot $\varepsilon=0.1$",
       "reserve_0.2": r"reserved slot $\varepsilon=0.2$", "thompson": "Thompson sampling"}
META = {"Creator": None, "Producer": None, "CreationDate": None}


def rc():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def get(w, name, sec="main"):
    return next((r for r in w[sec] if r["name"] == name), None)


def fig_lockin(res):
    rc()
    fig, axs = plt.subplots(2, 3, figsize=(10, 5.4)); fig.subplots_adjust(wspace=0.32, hspace=0.42)
    for i, kind in enumerate(WORLDS):
        if kind not in res:
            continue
        w = res[kind]
        for name, st in STY.items():
            r = get(w, name)
            if r is None:
                continue
            c = r["k"]["curves"]; x = np.arange(1, len(c["top20_share"]["mean"]) + 1); ck = np.array(r["checkpoints"])
            for j, (key, xx) in enumerate((("top20_share", x), ("distinct", ck), ("spearman_true", x))):
                m, lo, hi = (np.array(c[key][q], float) for q in ("mean", "lo", "hi"))
                if key == "top20_share":      # 10-round moving mean for legibility
                    kern = np.ones(10) / 10
                    m, lo, hi = (np.convolve(np.nan_to_num(a), kern, mode="valid") for a in (m, lo, hi)); xx = x[9:]
                axs[i, j].plot(xx, m, color=st["color"], ls=st["ls"], lw=1.2, marker=st["marker"], ms=3,
                               markevery=max(len(xx) // 8, 1), label=LAB[name])
                axs[i, j].fill_between(xx, lo, hi, color=st["color"], alpha=0.15, lw=0)
        axs[i, 0].set_ylabel("share of selections to the top 20\n(10-round mean)"); axs[i, 0].set_ylim(-0.03, 1.03)
        axs[i, 1].set_ylabel("distinct providers ever selected"); axs[i, 1].set_yscale("log")
        axs[i, 2].set_ylabel("Spearman, standing vs true\nsuccess probability")
        for j in range(3):
            axs[i, j].set_xlabel("round after entry")
            axs[i, j].set_title(f"{'ABCDEF'[3 * i + j]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
    axs[0, 2].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(os.path.join(HERE, "fig_lockin_time.pdf"), bbox_inches="tight", metadata=META); plt.close(fig)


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
            last = str(r["rounds"][-1])
            for ax, rows, yl in ((axs[0, i], r["p_top20"][last], f"share in the top 20 at round {last}"),
                                 (axs[1, i], r["sel_mean"], "selections received over the horizon")):
                m = np.array([q["mean"] for q in rows]); lo = np.array([q["lo"] for q in rows]); hi = np.array([q["hi"] for q in rows])
                ax.errorbar(lev + off, m, yerr=[m - lo, hi - m], color=st["color"], ls=st["ls"], marker=st["marker"], ms=4,
                            lw=1.2, capsize=2, label=LAB[name])
                ax.set_xlabel("randomised head start (interactions)"); ax.set_ylabel(yl); ax.set_xticks(lev)
        axs[0, i].set_ylim(-0.04, 1.04)
        axs[0, i].set_title(f"{'AB'[i]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
        axs[1, i].set_title(f"{'CD'[i]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
    axs[0, 0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.savefig(os.path.join(HERE, "fig_headstart.pdf"), bbox_inches="tight", metadata=META); plt.close(fig)


def fig_discovery(res):
    rc()
    fig, axs = plt.subplots(2, 3, figsize=(10.4, 5.4)); fig.subplots_adjust(wspace=0.36, hspace=0.45)
    for i, kind in enumerate(WORLDS):
        if kind not in res:
            continue
        w = res[kind]
        rows = [r for r in w["main"] if r["policy"] != "thompson"]
        rows.sort(key=lambda r: r["eps"])
        ts = get(w, "thompson")
        xs = list(range(len(rows))); H = len(rows[0]["discovery_curve"])
        ax = axs[i, 0]
        for x, r in zip(xs, rows):
            hit = r["rounds_shortlist"]; nc = r["n_seeds"] - len(hit)
            ax.plot([x] * len(hit), hit, "o", color="#000000", ms=3.5, alpha=0.75)
            if nc:
                ax.plot([x], [H], "o", mfc="none", color="#000000", ms=6)
                ax.annotate(f"{nc}/{r['n_seeds']}", (x, H), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5)
            if r["median_rounds_shortlist"] is not None:
                ax.plot([x - 0.3, x + 0.3], [r["median_rounds_shortlist"]] * 2, color="#000000", lw=1.5)
        if ts is not None:
            x = len(rows); hit = ts["rounds_shortlist"]; nc = ts["n_seeds"] - len(hit)
            ax.plot([x] * len(hit), hit, "x", color="#555555", ms=4)
            if nc:
                ax.plot([x], [H], "o", mfc="none", color="#555555", ms=6)
                ax.annotate(f"{nc}/{ts['n_seeds']}", (x, H), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5)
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
        base = rows[0]["matching_quality"]["mean"]
        for r in rows + ([ts] if ts is not None else []):
            y = r["mean_rounds_censored"]; x = -r["quality_minus_standing"]["mean"] if "quality_minus_standing" in r else base - r["matching_quality"]["mean"]
            mk = "x" if r["policy"] == "thompson" else "o"
            ax.errorbar([x], [y["mean"]], yerr=[[y["mean"] - y["lo"]], [y["hi"] - y["mean"]]], color="#000000" if mk == "o" else "#555555",
                        marker=mk, ms=4, capsize=2, mfc="none" if r["seeds_shortlisted"] == 0 else None)
            ax.annotate("TS" if mk == "x" else f"{r['eps']:g}", (x, y["mean"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
        ax.axvline(0, color="#cccccc", lw=0.6); ax.set_xlabel("matching quality lost against standing only\n(negative: gained)")
        ax.set_ylabel(f"mean rounds to shortlist\n(censored at {H})"); ax.set_ylim(0, H * 1.08)
        for j in range(3):
            axs[i, j].set_title(f"{'ABCDEF'[3 * i + j]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
    fig.savefig(os.path.join(HERE, "fig_discovery_eps.pdf"), bbox_inches="tight", metadata=META); plt.close(fig)


def fig_selective(res):
    rc()
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.2)); fig.subplots_adjust(wspace=0.3, hspace=0.45)
    for i, kind in enumerate(WORLDS):
        if kind not in res:
            continue
        w = res[kind]
        for name in ("standing", "reserve_0.1", "thompson"):
            r = get(w, name)
            if r is None:
                continue
            st = STY[name]; c = r["k"]["curves"]; x = np.arange(1, len(c["auc_true"]["mean"]) + 1)
            kern = np.ones(10) / 10
            a = np.convolve(np.nan_to_num(np.array(c["auc_logged"]["mean"], float), nan=0.5), kern, mode="valid")
            axs[0, i].plot(x[9:], a, color=st["color"], ls=st["ls"], lw=1.2, label=LAB[name] + ", logged outcomes")
            axs[0, i].plot(x, c["auc_true"]["mean"], color=st["color"], ls=st["ls"], lw=2.4, alpha=0.45, label=LAB[name] + ", true quality")
            ck = np.array(r["checkpoints"])
            m = np.array(c["sp_logged1"]["mean"], float)
            axs[1, i].plot(ck, m, color=st["color"], ls=st["ls"], lw=1.2, marker=st["marker"], ms=3)
            axs[1, i].plot(x, c["spearman_true"]["mean"], color=st["color"], ls=st["ls"], lw=2.4, alpha=0.45)
        axs[0, i].axhline(0.5, color="#cccccc", lw=0.6)
        axs[0, i].set_ylabel("AUC of standing"); axs[0, i].set_xlabel("round after entry")
        axs[1, i].set_ylabel("Spearman of standing\n(thin: logged success rate; thick: true)"); axs[1, i].set_xlabel("round after entry")
        axs[0, i].set_title(f"{'AB'[i]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
        axs[1, i].set_title(f"{'CD'[i]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}", loc="left")
    axs[0, 1].legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(os.path.join(HERE, "fig_selective_labels.pdf"), bbox_inches="tight", metadata=META); plt.close(fig)


def fig_delay(res):
    rc()
    ok = [k for k in WORLDS if k in res and res[k]["delay"]]
    if not ok:
        return
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.0)); fig.subplots_adjust(wspace=0.28, hspace=0.45)
    ls = {0: "-", 5: "--", 20: ":"}
    for i, kind in enumerate(WORLDS):
        if kind not in ok:
            continue
        w = res[kind]
        for j, name in enumerate(("reserve_0.1", "thompson")):
            ax = axs[j, i]
            rs = [r for r in [get(w, name)] + [x for x in w["delay"] if x["name"] == name] if r is not None]
            common = sorted(set.intersection(*[set(r["seeds"]) for r in rs]))
            for r in rs:
                tt = [t for sd, t in zip(r["seeds"], r["ttt_per_seed"]) if sd in common]
                x = np.arange(1, len(r["discovery_curve"]) + 1)
                cv = [float(np.mean([(t is not None and t <= c) for t in tt])) for c in x]
                ax.step(x, cv, where="post", color="#000000", ls=ls.get(r["delay"], "-"), lw=1.3, label=f"delay {r['delay']} rounds")
            ax.text(0.98, 0.04, f"{len(common)} seeds", transform=ax.transAxes, ha="right", fontsize=6.5)
            ax.set_ylim(-0.03, 1.03); ax.set_xlabel("round after entry"); ax.set_ylabel("share of seeds: best newcomer\nshortlisted by this round")
            ax.set_title(f"{'ABCD'[2 * j + i]}. {'Forest world' if kind == 'forest' else 'Synthetic graph'}, {LAB[name]}", loc="left", fontsize=7.5)
    axs[0, 0].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.savefig(os.path.join(HERE, "fig_delay.pdf"), bbox_inches="tight", metadata=META); plt.close(fig)


# ---------------- LaTeX ----------------
def f3(x, nd=3):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def fi(x):
    return "--" if x is None or not np.isfinite(x) else f"{x:,.0f}".replace(",", "{,}")


def snippet(res):
    L = []
    L.append("% snippet_lockin.tex: generated by analyze_lockin.py from results_lockin.json. Do not edit by hand.")
    L.append("\\begin{table}[t]\n\\centering\\small")
    L.append("\\caption{Lock-in and the price of exploration in the design of Table~\\ref{tab:q3} ($\\psi = 1$, newcomers stay "
             "fresh, 200 rounds after entry, 10 seeds). Rows: share $\\varepsilon$ of selections reserved for fresh providers "
             "($\\varepsilon = 0$ is standing alone) and Thompson sampling. Top-20 share: share of the intent's selections "
             "that go to the current top 20 by standing. Distinct: providers of the intent that receive at least one "
             "selection. $\\rho$: Spearman correlation between standing and true success probability over eligible "
             "providers at round 200. Shortlisted: seeds (of 10) in which the best newcomer reaches standing rank 20; "
             "rounds: median round of doing so, given when at least half the seeds do. Quality: mean success probability "
             "of all matches. Regret: per selection against the capacity-capped oracle. The first three measures are for the "
             "newcomers' intent.}")
    L.append("\\label{tab:lockin}\n\\setlength{\\tabcolsep}{3.4pt}")
    L.append("\\begin{tabular}{@{}lccccccc@{}}\n\\toprule")
    L.append(" & top-20 share & distinct & $\\rho$ & shortlisted & rounds & quality & regret \\\\")
    for kind in WORLDS:
        if kind not in res:
            continue
        w = res[kind]
        ne = w["main"][0]["k"]["n_elig"]["mean"]
        L.append("\\midrule")
        L.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{'simulation seeded by real data' if kind == 'forest' else 'synthetic'}}} "
                 f"(mean {fi(ne)} eligible providers in the intent)}} \\\\")
        rows = sorted([r for r in w["main"] if r["policy"] != "thompson"], key=lambda r: r["eps"]) + [r for r in w["main"] if r["policy"] == "thompson"]
        for r in rows:
            nmz = "Thompson sampling" if r["policy"] == "thompson" else (f"$\\varepsilon = {r['eps']:g}$" + (" (standing)" if r["eps"] == 0 else ""))
            k = r["k"]
            med = r["median_rounds_shortlist"]
            L.append(f"{nmz} & {f3(k['top20_share']['mean'])} & {fi(k['distinct_end']['mean'])} & {f3(k['spearman_true_end']['mean'])} & "
                     f"{r['seeds_shortlisted']} & {'--' if med is None else f'{med:g}'} & {f3(r['matching_quality']['mean'])} & "
                     f"{f3(r['regret_per_selection']['mean'])} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    # selective labels
    L.append("\\begin{table}[t]\n\\centering\\small")
    L.append("\\caption{Selective labels at round 200 in the newcomers' intent (same runs as Table~\\ref{tab:lockin}). "
             "Logged: providers with at least one observed outcome. $\\rho_{\\mathrm{log}}$: Spearman correlation between "
             "standing and the logged success rate over logged providers. $\\rho_{\\mathrm{true}}$: Spearman correlation "
             "between standing and true success probability over all eligible providers. Bias: "
             "$\\rho_{\\mathrm{log}} - \\rho_{\\mathrm{true}}$ with a 95\\% bootstrap interval over seeds. "
             "AUC columns: AUC of standing for the outcomes logged in a round (mean over rounds) and for true success "
             "under uniform exposure of all eligible providers.}")
    L.append("\\label{tab:sellabels}\n\\setlength{\\tabcolsep}{3.4pt}")
    L.append("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule")
    L.append(" & logged & $\\rho_{\\mathrm{log}}$ & $\\rho_{\\mathrm{true}}$ & bias & AUC logged & AUC true \\\\")
    for kind in WORLDS:
        if kind not in res:
            continue
        w = res[kind]
        L.append("\\midrule")
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{'simulation seeded by real data' if kind == 'forest' else 'synthetic'}}}}} \\\\")
        rows = sorted([r for r in w["main"] if r["policy"] != "thompson"], key=lambda r: r["eps"]) + [r for r in w["main"] if r["policy"] == "thompson"]
        for r in rows:
            nmz = "Thompson sampling" if r["policy"] == "thompson" else (f"$\\varepsilon = {r['eps']:g}$" + (" (standing)" if r["eps"] == 0 else ""))
            k = r["k"]; b = k["bias_sp_logged1"]
            L.append(f"{nmz} & {fi(k['n_logged1']['mean'])} & {f3(k['sp_logged1']['mean'])} & {f3(k['spearman_true_end']['mean'])} & "
                     f"${f3(b['mean'], 2)}$ [${f3(b['lo'], 2)}$, ${f3(b['hi'], 2)}$] & {f3(k['auc_logged_round']['mean'])} & {f3(k['auc_true']['mean'])} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    with open(os.path.join(HERE, "snippet_lockin.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("ok snippet_lockin.tex")


if __name__ == "__main__":
    res = aggregate()
    for fn in (fig_lockin, fig_head, fig_discovery, fig_selective, fig_delay):
        try:
            fn(res)
            print("ok", fn.__name__)
        except Exception as e:                      # a missing part must not block the others
            print("figure skipped:", fn.__name__, repr(e))
    snippet(res)
