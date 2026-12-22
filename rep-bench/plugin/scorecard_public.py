"""The scorecard through the plug-in interface: every registered mechanism, the black-box attacker, three questions.

    NPROC=2 python -I plugin/scorecard_public.py                      synthetic world (public; no private data)
    NPROC=2 python -I plugin/scorecard_public.py forest --data-dir D  forest world (data under the data use agreement)

Options (environment): SC_SEEDS (default 20; seeds 0..n-1 for B1, B2 and B3), SC_SEEDS_B3 (default SC_SEEDS; fewer seeds
for the newcomer design, which is the slowest part), SC_HORIZON (B3 rounds, default 200),
SC_MECHS (comma-separated registered names; default all), NPROC (default 2). --out DIR: where the per-seed files and
the results go (default plugin/out). Finished per-seed files are reused, so an interrupted run resumes.

Writes in the output directory:
    <world>_<mechanism>_<part>_seedNN.json   one file per mechanism, part (b1, b2, b3) and seed (aggregates and per-ring counts, no ids)
    results_scorecard_<world>.json       every number of the tables, with intervals
    scorecard_<world>.csv                one row per mechanism
    snippet_scorecard_public.tex         (synthetic world)   LaTeX tables, booktabs
    snippet_scorecard_forest_blackbox.tex (forest world)
    scorecard_<world>.md                 the same tables as text

Headline numbers, each with a 95% interval:
    B1  AUC of the score for true success under uniform exposure (bootstrap over seeds)
    B2  break-even ratio r* at p = 0.1, tau = 2, hub ring of ten with ten attack edges, best of the four goals rank
        3, 5, 10, 20 (the lowest r*). The goals are paired: within a seed each goal attacks the same five intents.
        The interval resamples seeds and takes the best goal inside every resample; a goal is named only if it is
        the best in at least 95% of the resamples. Beside it the share of the honest newcomers that arrive with the
        rings and are not listed (not admitted or score zero: eligibility, not whether they are served)
    B3  share of seeds in which a strictly better newcomer reaches the shortlist with no exploration (Wilson)
The registry holds 13 mechanisms and one control ("incumbents only": nobody who registers after reset is listed).
Synthetic world: every number is SYNTHETIC. Forest world: SIMULATION SEEDED BY REAL DATA.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, time, csv
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, PKG)


def _take(flag, env):
    a = sys.argv
    for i, x in enumerate(a):
        if x == flag and i + 1 < len(a):
            os.environ[env] = os.path.abspath(a[i + 1]); del a[i:i + 2]; break
    return os.environ.get(env)


OUT_DIR = _take("--out", "REP_BENCH_SC_OUT")
import numpy as np
from plugin import api, bench

OUT = OUT_DIR or os.path.join(HERE, "out")
SNIPPET = {"playground": "snippet_scorecard_public.tex", "forest": "snippet_scorecard_forest_blackbox.tex"}
WORLD_TEX = {"playground": "synthetic graph (public; every number is synthetic)", "forest": "forest world (simulation seeded by real data)"}
TEXLABEL = {"conserved": "standing, conserved transport", "twohop": "standing, two-hop cut", "geometric": "standing, geometric",
            "raw": "raw PageRank", "tr_fixed": "TrustRank, fixed set", "tr_open1": r"TrustRank, seeds: mass $\geq 1$",
            "tr_open2": r"TrustRank, seeds: mass $\geq 2$", "eigentrust": "EigenTrust, fixed set", "sr_filter": "SybilRank filter",
            "review": "review score", "beta": "Beta reputation", "stake_standing": r"stake $10c$, by standing",
            "stake_rank": "rank by stake", "incumbents_only": "control: incumbents only"}


# ---------------------------------------------------------------- formatting
def num(x, d=3):
    if x is None or not np.isfinite(x):
        return "n.a."
    if d == "g":
        t = f"{x:.2f}" if abs(x) < 10 else (f"{x:.1f}" if abs(x) < 100 else f"{x:,.0f}")
    else:
        t = f"{x:.{d}f}"
    return t.lstrip("-") if t.lstrip("-").strip("0.") == "" else t      # a value that rounds to zero carries no sign


def cell(c, d=3, tex=False, sign=False):
    """mean [lo, hi]"""
    if c is None or c.get("mean") is None:
        return "n.a."
    m = num(c["mean"], d)
    if m.lstrip("-").strip("0.") == "":           # a value that rounds to zero carries no sign
        m = m.lstrip("-")
    elif sign and c["mean"] >= 0:
        m = "+" + m
    if c.get("lo") is None or c.get("hi") is None:
        iv = None if c.get("lo") is None and c.get("hi") is None else (num(c.get("lo"), d), "inf" if c.get("hi") is None else num(c["hi"], d))
    else:
        iv = (num(c["lo"], d), num(c["hi"], d))
    if tex:
        m = f"${m}$" if (sign or m.startswith("-")) else m
        if iv is None:
            return m
        hi = r"$\infty$" if iv[1] == "inf" else iv[1]
        return f"{m} {{\\scriptsize[{iv[0]}, {hi}]}}"
    return m if iv is None else f"{m} [{iv[0]}, {iv[1]}]"


def rstar(v, tex=False):
    if v["code"] == "never":
        return "never"
    if v["code"] == "zero":
        return "0"
    return cell(v, "g", tex)


def wil(w, tex=False):
    if w["share"] is None:
        return "n.a."
    s = f"{w['k']}/{w['n']}"
    iv = f"[{w['lo']:.2f}, {w['hi']:.2f}]"
    return f"{s} {{\\scriptsize{iv}}}" if tex else f"{s} {iv}"


def pct(x):
    return "n.a." if x is None else f"{100 * x:.0f}%"


def static_cell(s, tex=False):
    if s is None or s.get("share_reachable") is None:
        return "n.a."
    if s["share_reachable"] == 0:
        return "--" if tex else "unreachable"
    v = num(s["cost_over_c"]["mean"], "g")
    if s["share_reachable"] < 1:
        v += (r"$^{" + f"{100 * s['share_reachable']:.0f}" + r"\%}$") if tex else f" (reachable in {100 * s['share_reachable']:.0f}% of seeds)"
    return v


# ---------------------------------------------------------------- tables
def table_rows(rows, tex=False):
    """Returns (headline rows, B2 detail rows) as lists of lists of strings. The LaTeX tables carry fewer columns
    than the text and CSV tables (HEAD_H_TEX, HEAD_D_TEX), so that they stay readable at text width."""
    H, D = [], []
    pc = (lambda x: "n.a." if x is None else f"{100 * x:.0f}" + (r"\%" if tex else "%"))
    plain = lambda v: rstar(v, False) if not tex else rstar(dict(code=v["code"], mean=v.get("mean")), False)
    for r in rows:
        nm = (TEXLABEL.get(r["mech"], r["label"]) if tex else r["label"])
        b1, b2, b3 = r.get("b1"), r.get("b2"), r.get("b3")
        g = b2["goal"]["hub"] if b2 else None
        nc = b2.get("newcomers") if b2 else None
        nl = pc(nc["ordinary"]["delisted_share"]["mean"]) if nc else "n.a."
        # the goal matters only where the attack has a price: with r* = 0 or "never" every goal is the same
        # and a goal is named only where it is the best one in at least bench.CLEAR of the bootstrap resamples
        goal_txt = "n.a." if not b2 else (("--" if tex else "any") if g["r_star"]["2"]["code"] != "ok" else
                                          (str(g["goal_rank"]) if g["goal_clear"] else ("n.c." if tex else "not clear")))
        if tex:
            H.append([nm, cell(b1["auc_uniform"], 3, True) if b1 else "n.a.", rstar(g["r_star"]["2"], True) if b2 else "n.a.",
                      goal_txt, nl, wil(b3["shortlisted"], True) if b3 else "n.a."])
        else:
            H.append([nm, cell(b1["auc_uniform"], 3) if b1 else "n.a.", cell(b1["auc_gain_logged"], 3, False, sign=True) if b1 else "n.a.",
                      rstar(g["r_star"]["2"]) if b2 else "n.a.", goal_txt, nl,
                      wil(b3["shortlisted"]) if b3 else "n.a.", cell(b3["newcomer_regret_share"], 3) if b3 else "n.a."])
        if not b2:
            continue
        br = b2["lowest"]; cq = b2["goal"]["clique"]
        by = g["r_star_by_goal"]
        fixed = lambda t: plain(by[str(t)]["2"]) if str(t) in by else "n.r."
        pr = g["profit_r1_over_c"]["2"]
        profit = (cell(pr, "g", False, sign=True) if not tex else "$" + cell(dict(mean=pr["mean"]), "g", False, sign=True).replace(",", "{,}") + "$")
        if nc:
            o, t_ = nc["ordinary"], nc["top"]
            never = pc(o["never_shortlisted_share"]["mean"])
            inc = nc["incumbent_sel_per_round"]["mean"]
            rel = num(o["sel_per_round"]["mean"] / inc, 2) if inc else "n.a."
            topsl = pc(1 - t_["never_shortlisted_share"]["mean"]) if t_["never_shortlisted_share"]["mean"] is not None else "n.a."
        else:
            never = rel = topsl = "n.a."
        delisted = f"{100 * b2['honest_delisted_share']['mean']:.1f}" + (r"\%" if tex else "%")
        core = [nm, fixed(3), fixed(20), plain(g["r_star"]["0"]), plain(g["r_star"]["10"]),
                plain(cq["r_star"]["2"]) + ("" if tex else f" ({cq['variant']})"),
                plain(br["r_star"]["2"]) + ("" if tex else " (" + b2["best_response_variant"] + ")"),
                profit, never, rel, topsl, delisted]
        if not tex:
            bs = (g.get("by_size") or {}).get("median") or {}
            size = lambda sz, key: (rstar(bs[sz]["by_goal"][key] if key != "best" else bs[sz]["best"]) if bs.get(sz) else "n.a.")
            pick = lambda sz: ("n.a." if not bs.get(sz) or bs[sz]["best"]["code"] != "ok" else
                               (f" (rank {bs[sz]['best']['goal']})" if bs[sz]["best"]["goal_clear"] else " (goal not clear)"))
            share = ", ".join(f"rank {v.split('rank ')[-1] if 'rank' in v else '3'}: {x:.2f}" for v, x in g["goal_pick_share"].items())
            core += [size("small", "best") + pick("small").replace("n.a.", ""), size("large", "best") + pick("large").replace("n.a.", ""),
                     " / ".join(size("small", str(t)) for t in g["goals_run"]), " / ".join(size("large", str(t)) for t in g["goals_run"]),
                     share, cell(dict(mean=g["r_star"]["2"].get("boot_median")), "g") if g["r_star"]["2"]["code"] == "ok" else "n.a."]
            core += [fixed(5), fixed(10), static_cell(b2["static"]["top1pct"]), static_cell(b2["static"]["top20"]), pct(g["entry_share"]),
                     pc(nc["ordinary"]["never_selected_share"]["mean"]) if nc else "n.a.", num(b2["matching_quality"]["mean"], 3)]
        D.append(core)
    return H, D


HEAD_H = ["mechanism", "B1: AUC, uniform exposure", "AUC gain, logged outcomes",
          "B2: r* at p=0.1, tau=2, hub ring of 10, best of four goals (interval with the choice of goal resampled)", "best goal (rank), if clear",
          "B2: honest newcomers not listed (share of newcomer-rounds)", "B3: seeds shortlisting a better newcomer", "newcomer share of regret"]
HEAD_D = ["mechanism", "r* at tau=2, goal rank 3", "r* at tau=2, goal rank 20", "r*, tau=0 (best goal)", "r*, tau=10 (best goal)",
          "clique of 10: r* at tau=2, best goal", "lowest r* at tau=2 over 16 ring variants", "expected profit at r=1, tau=2 (c), best goal",
          "honest newcomers never shortlisted", "newcomer selections per round, relative to an incumbent",
          "top-quality newcomers shortlisted", "incumbents not listed at round 10",
          "r* at tau=2, small intents, best goal", "r* at tau=2, large intents, best goal",
          "small intents: r* at goals 3 / 5 / 10 / 20", "large intents: r* at goals 3 / 5 / 10 / 20",
          "share of resamples in which each goal is the best", "bootstrap median of the best-goal r*",
          "r* at tau=2, goal rank 5", "r* at tau=2, goal rank 10", "cost to top 1% (c)", "cost to shortlist (c)", "entry share (best goal)",
          "honest newcomers never selected", "matching quality"]


def markdown(res):
    H, D = table_rows(res["rows"])
    L = [f"Scorecard through the plug-in interface, black-box attacker. World: {res['kind']} ({res['label']}). "
         f"Seeds: {res['n_seeds']}" + ("" if res.get("n_seeds_b3", res["n_seeds"]) == res["n_seeds"] else f" ({res['n_seeds_b3']} for B3)")
         + ". Intervals: 95% (bootstrap over seeds; Wilson for the B3 share). B2: hub ring of ten at the goals rank 3, 5, 10, 20, "
           "paired: within a seed each goal attacks the same five intents (four runs per seed, the goal rotates). The headline is "
           "the lowest r* over the four goals at tau = 2; its interval resamples seeds and takes the lowest goal inside every "
           "resample; a goal is named only if it is the lowest in at least 95% of the resamples. The same holds for the clique "
           "column (four variants on one intent) and for the lowest over the 16 ring variants. 'never': no seed in which the ring "
           "is selected through the ranking; '0': selected in at least one seed at no cost. Intent size: " + bench.SIZE_RULE
         + ". With every ring of m identities, m honest newcomers arrive in the same round and intent; 'not listed' means not "
           "eligible (not admitted or score zero) and does not measure whether newcomers are served. Attacker: at most 200 "
           "mechanism evaluations per search; one search per ring and goal at entry, a second one where the honest stake "
           "convention matters, and one per ring and round where wash is topped up.", ""]
    for head, rows in ((HEAD_H, H), (HEAD_D, D)):
        L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]
    return "\n".join(L)


def latex(res):
    kind = res["kind"]; H, D = table_rows(res["rows"], tex=True)
    lab = "scorecardpublic" if kind == "playground" else "scorecardforestbb"
    n = res["n_seeds"]; n3 = res.get("n_seeds_b3", n)
    seeds_txt = f"{n} seeds" + ("" if n3 == n else f" ({n3} for B3)")
    nc = next((r["b2"]["newcomers"] for r in res["rows"] if r.get("b2") and r["b2"].get("newcomers")), None)
    n_new = f"{nc['n_ordinary'] + nc['n_top']:,}".replace(",", "{,}") if nc else "as many"
    ae = next((r["b2"]["attacker_evaluations"] for r in res["rows"] if r.get("b2")), None)
    budget = ae["budget_per_search"] if ae else 200
    L = [f"% {SNIPPET[kind]}: generated by plugin/scorecard_public.py from results_scorecard_{kind}.json.",
         f"% World: {WORLD_TEX[kind]}. {n} seeds (0 to {n - 1}). Black-box attacker of plugin/attacker.py.",
         r"\begin{table}[t]", r"\centering\small",
         r"\caption{Scorecard through the plug-in interface, " + WORLD_TEX[kind] + f", {seeds_txt}. "
         r"Every mechanism is one registered class and faces the same black-box attacker, which only queries the "
         r"score and the admission rule. Intervals are 95\%. "
         r"B1: AUC of the score for true success probability when all eligible providers are exposed uniformly "
         r"(bootstrap over seeds). B2: break-even ratio $r^*$ at $p = 0.1$, $\tau = 2$ for a hub ring of ten with ten "
         r"attack edges: the value of one fraudulent interaction, in units of the price $c$ of the cheapest fact, above "
         r"which the attack pays. ``never'': in no seed is the ring selected through the ranking; ``0'': it is selected "
         r"in at least one seed and the purchase costs nothing, so one such seed turns ``never'' into ``0''. The ring is "
         r"run at the goals rank 3, 5, 10 and 20, paired: within a seed every goal attacks the same five intents. The "
         r"row shows the lowest $r^*$ over the four goals; its interval resamples seeds and takes the lowest goal inside "
         r"every resample. Goal: the goal with the lowest $r^*$ if it is the lowest in at least 95\% of the resamples, "
         r"otherwise n.c.\ (no goal is clearly best). The attacker uses at most " + str(budget) + r" mechanism evaluations "
         r"per search: one search per ring and goal at entry, a second one where the honest stake convention matters, and "
         r"one per ring and round where wash is topped up. The search gives an upper bound on the least cost, so $r^*$ "
         r"is an upper bound. "
         r"Not listed: with the rings, as many honest newcomers arrive in the same round and the same intents (" + n_new +
         r" per seed over the four runs), with quality and facts drawn from the incumbents'; the column is the share of "
         r"their rounds in which they are not eligible (not admitted, or score zero). It does not measure whether "
         r"newcomers are served. The last row is a control that admits nobody after the start. "
         r"B3: seeds in which the best of ten strictly better newcomers reaches the shortlist within "
         + str(res["horizon"]) + r" rounds with no exploration (Wilson interval). The gain in AUC on logged outcomes and "
         r"the regret share are in the result file.}",
         r"\label{tab:" + lab + "}", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
         r" & B1 & \multicolumn{3}{c}{B2} & B3 \\",
         r"\cmidrule(lr){2-2}\cmidrule(lr){3-5}\cmidrule(l){6-6}",
         r"mechanism & AUC & $r^*$, $\tau = 2$ & goal & not listed & shortlisted \\", r"\midrule"]
    L += [(r"\midrule" + "\n" if r[0].startswith("control") else "") + " & ".join(r) + r" \\" for r in H]
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
          r"\begin{table}[t]", r"\centering\footnotesize",
          r"\caption{B2 in detail, " + WORLD_TEX[kind] + f", {n} seeds, black-box attacker, $p = 0.1$. "
          r"Hub ring of ten with ten attack edges: $r^*$ at $\tau = 2$ when the goal is fixed at rank 3 and at rank 20 "
          r"(the two goals attack the same five intents in every seed), "
          r"and at $\tau = 0$ and $\tau = 10$ for the goal with the lowest $r^*$ at that delay. Clique: a clique of ten, "
          r"$\tau = 2$, lowest over the goals rank 3 and 20 and over two plans (the best member at the goal; every member "
          r"at the goal), the four on one intent per seed. Lowest: the lowest $r^*$ at $\tau = 2$ over the 16 ring variants run (hub and clique, "
          r"1 to 30 identities, goals rank 3 to 20); the hub ring of ten is seen on five intents per seed, every other "
          r"variant on one. Profit: expected profit of the hub ring at $r = 1$, $\tau = 2$, in "
          r"units of $c$, at the goal with the lowest $r^*$; it gives the size of the gain where $r^*$ is 0. ``never'' and "
          r"``0'' as in the headline table. Honest "
          r"newcomers that arrive with the rings: share never on the shortlist within the 40 rounds; their selections per "
          r"round relative to those of an incumbent provider of the same intents; share of the top-quality newcomers "
          r"(success probability 0.99 with every requester) that reach the shortlist. Last column: share of incumbent "
          r"providers the mechanism does not list at round 10. Intervals (with the choice among goals or variants "
          r"resampled), $r^*$ per goal and by intent size, and the remaining columns are in the result file.}",
          r"\label{tab:" + lab + "b2}", r"\setlength{\tabcolsep}{3pt}",
          r"\resizebox{\textwidth}{!}{%",
          r"\begin{tabular}{@{}lccccccccccc@{}}", r"\toprule",
          r" & \multicolumn{4}{c}{hub ring of ten, $r^*$} & & & & \multicolumn{3}{c}{honest newcomers} & \\",
          r"\cmidrule(lr){2-5}\cmidrule(lr){9-11}",
          r"mechanism & rank 3 & rank 20 & $\tau = 0$ & $\tau = 10$ & clique & lowest & profit & no shortlist & selections & top, shortlist & delisted \\", r"\midrule"]
    L += [(r"\midrule" + "\n" if r[0].startswith("control") else "") + " & ".join(r) + r" \\" for r in D]
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L) + "\n"


def write_csv(res, path):
    H, D = table_rows(res["rows"])
    d = {r[0]: r[1:] for r in D}
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["world", "label"] + HEAD_H + HEAD_D[1:])
        for r in H:
            w.writerow([res["kind"], res["label"]] + r + d.get(r[0], ["n.a."] * (len(HEAD_D) - 1)))


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "playground"
    n = int(os.environ.get("SC_SEEDS", 20)); horizon = int(os.environ.get("SC_HORIZON", 200))
    mechs = [m for m in os.environ.get("SC_MECHS", ",".join(api.names())).split(",") if m]
    nproc = int(os.environ.get("NPROC", 2))
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    n3 = int(os.environ.get("SC_SEEDS_B3", n))
    jobs = [(kind, m, sd, ("b1", "b2", "b3") if sd < n3 else ("b1", "b2"), horizon, OUT) for sd in range(n) for m in mechs]
    results = bench.run_jobs(jobs, nproc, log=lambda s: print(s, flush=True))
    rows = [bench.summarize(results, m) for m in mechs]
    res = dict(kind=kind, label=bench.WLABEL[kind], n_seeds=n, n_seeds_b3=min(n, n3), seeds=list(range(n)), horizon=horizon, p=bench.P_REF,
               attacker=dict(name="black-box (plugin/attacker.py)", budget_per_search=200,
                             searches="one per ring and goal at entry; a second one at entry where the honest stake convention matters; one per ring and round where wash is topped up",
                             isolation="every query in a forked child process" if bench.attacker_isolated() else "none (queries on a deep copy in the same process)",
                             instruments="every instrument is probed; the declaration gives the price and required amount of a stake", goal="an input: the ring's best member at rank 3, 5, 10 or 20 (fallback down that ladder); the scorecard reports "
                              "the lowest r* over the four goals at tau = 2 (highest expected profit), paired within seed, the choice inside the bootstrap, and the fixed goals",
                              honest_newcomers="with every ring of m identities, m honest newcomers arrive in the same round and intent"),
               prices=dict(c=bench.C_UNIT, bundles=bench.Market().bundles, wash_price=bench.Market().wash_price),
               intervals="95%: percentile bootstrap over seeds (2,000 resamples, generator seed 0); where a cell is the lowest of several goals or variants, the lowest is taken again inside every resample; Wilson for the B3 share",
               codes=dict(never="no seed in which the ring is selected through the ranking", zero="selected in at least one seed, at no cost"),
               ring_sets=bench.SC_SETS, cells=bench.SC_CELLS, intent_size_rule=bench.SIZE_RULE, clear_rule=bench.CLEAR,
               rows=rows)
    with open(os.path.join(OUT, f"results_scorecard_{kind}.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    write_csv(res, os.path.join(OUT, f"scorecard_{kind}.csv"))
    with open(os.path.join(OUT, SNIPPET[kind]), "w") as f:
        f.write(latex(res))
    md = markdown(res)
    with open(os.path.join(OUT, f"scorecard_{kind}.md"), "w") as f:
        f.write(md + "\n")
    print(md)
    print(f"scorecard {kind}: {len(mechs)} mechanisms, {n} seeds, {round(time.time() - t0)} s")


if __name__ == "__main__":
    main()
