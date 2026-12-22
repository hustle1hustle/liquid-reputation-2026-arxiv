"""Aggregate out/b1_*.json and out/b3_*.json into results_scorecard.json, snippet_scorecard.tex, tables.md and
fig_scorecard_b1.pdf. Mean and 95% percentile-bootstrap interval over seeds (2,000 resamples, generator seed 0, the
harness's boot_ci). Run: python analyze_scorecard.py"""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM)
from common import boot_ci
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL = "SIMULATION SEEDED BY REAL DATA"
ORDER = ["conserved", "twohop", "geometric", "raw", "tr_fixed", "tr_open1", "tr_open2", "eigentrust", "sr_filter",
         "review", "stake_S", "stake_rank", "stake_rank_buy"]
NAME = {"conserved": "standing, conserved transport", "twohop": "standing, two-hop cut",
        "geometric": "standing, geometric inheritance", "raw": "raw PageRank", "tr_fixed": "TrustRank, fixed trusted set",
        "tr_open1": "TrustRank, seeds: mass >= 1", "tr_open2": "TrustRank, seeds: mass >= 2",
        "eigentrust": "EigenTrust, fixed trusted set", "sr_filter": "SybilRank filter, then standing",
        "review": "review score", "stake_S": "stake S = 100, rank by standing", "stake_rank": "rank by stake",
        "stake_rank_buy": "rank by stake, newcomers post the 20th stake"}
TEX = {"conserved": "standing, conserved transport", "twohop": "standing, two-hop cut",
       "geometric": "standing, geometric inheritance", "raw": "raw PageRank", "tr_fixed": "TrustRank, fixed trusted set",
       "tr_open1": r"TrustRank, seeds: mass $\geq 1$", "tr_open2": r"TrustRank, seeds: mass $\geq 2$",
       "eigentrust": "EigenTrust, fixed trusted set", "sr_filter": "SybilRank filter, then standing",
       "review": r"review score, $c_w = 1$", "stake_S": r"stake $S = 100$, rank by standing", "stake_rank": "rank by stake"}
# B2 columns exactly as in the paper (Table tab:scorecard); rows not there: n.r.
B2 = {"conserved": r"15.0 & 100\% & 32 & none & 1.7\% & 0.707",
      "raw": r"0 & 100\% & 42 & none & 0\% & 0.641",
      "tr_fixed": r"-- & 0\% & 42$^\dagger$ & -- & 2.2\% & 0.751",
      "tr_open1": r"17.0 & 65\% & 40 & none & 2.2\% & 0.687",
      "tr_open2": r"135 & 75\% & 10 & 0.010 & 2.2\% & 0.690",
      "eigentrust": r"-- & 0\% & 42$^\dagger$ & -- & 2.2\% & 0.750",
      "sr_filter": r"-- & 0\% & 0 & never pays & 31.3\% & 0.725",
      "review": r"0 & 100\% & 7 & never pays & 0\% & 0.919$^\ddagger$",
      "stake_S": r"15.0 & 100\% & 25 & 0.035 & 1.7\% & 0.707",
      "stake_rank": r"0 & 100\% & 35 & none & 0\% & 0.753"}
NR6 = "n.r. & n.r. & n.r. & n.r. & n.r. & n.r."


def ci(x):
    x = np.asarray([np.nan if v is None else v for v in x], float)
    m = boot_ci(x)
    return {"mean": m[0], "lo": m[1], "hi": m[2], "n": int(np.isfinite(x).sum())}


def load_runs(pattern):
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "out", pattern))):
        d = json.load(open(p))
        for r in d["runs"]:
            out.setdefault(r["name"], {})[d["seed"]] = r
    return out


def agg_b1(calib, pre=""):
    R = load_runs(f"{pre}b1_{calib}_*_seed*.json")
    res = {}
    keys = ["log_auc_score", "log_auc_activity", "log_auc_degree", "log_auc_raw", "log_nested_base", "log_nested_plus",
            "log_nested_delta", "uni_auc_per_intent", "uni_auc_per_intent_admitted", "uni_auc_pooled",
            "uni_auc_pooled_act", "uni_auc_pooled_deg", "uni_auc_pooled_raw", "uni_auc_score", "uni_nested_base",
            "uni_nested_delta", "match_quality", "pos_rate", "n_distinct_test", "delisted_share", "uni_zero_score_share"]
    for nm, by in R.items():
        sd = sorted(by)
        row = {"seeds": sd, "n_seeds": len(sd)}
        for kq in keys:
            row[kq] = ci([by[s].get(kq) for s in sd])
        if "conserved" in R and nm != "conserved":
            cm = [s for s in sd if s in R["conserved"]]
            for kq in ("log_auc_score", "log_nested_delta", "uni_auc_per_intent", "uni_auc_pooled", "uni_nested_delta", "match_quality"):
                row["minus_conserved_" + kq] = ci([by[s][kq] - R["conserved"][s][kq] for s in cm])
        res[nm] = row
    if "conserved" in res:
        res["stake_S"] = dict(res["conserved"], note="identical to the conserved run by construction, not simulated separately")
    return res, R


def agg_b3(pre=""):
    R = load_runs(f"{pre}b3_*_seed*.json")
    res = {}
    for nm, by in R.items():
        sd = sorted(by); g = [by[s] for s in sd]
        row = {"seeds": sd, "n_seeds": len(sd), "shortlisted_seeds": int(sum(r["shortlisted"] for r in g)),
               "first_rounds": sorted(r["first_round"] for r in g if r["shortlisted"]),
               "best_rank_end": ci([r["best_rank_end"] for r in g]), "mean_rank_end": ci([r["mean_rank_end"] for r in g]),
               "newcomer_selections": ci([r["nc_sel"] for r in g]),
               "newcomer_share_of_intent": ci([r["nc_sel"] / max(r["n_k"], 1) for r in g]),
               "quality": ci([r["p_sum"] / r["n_sel"] for r in g]),
               "regret_per_selection": ci([r["regret"] / r["n_sel"] for r in g]),
               "oracle_value_per_selection": ci([r["vstar"] / r["n_sel"] for r in g]),
               "nc_attr_share": ci([r["nc_attr"] / r["regret"] for r in g]),
               "gap": ci([r["gap"] for r in g]), "q_new": ci([r["q_new"] for r in g]),
               "stake_posted": ci([r["stake_posted"] for r in g]) if g[0]["stake_posted"] is not None else None,
               "newcomers_admitted_end": ci([r["newcomers_admitted_end"] for r in g]),
               "seeds_no_newcomer_admitted_end": int(sum(r["newcomers_admitted_end"] == 0 for r in g))}
        for kq in ("n_elig", "n_admitted_elig", "newcomers_admitted", "newcomers_positive_score", "incumbents_positive_score",
                   "best_rank", "mean_rank", "incumbents_above_best", "incumbents_tied_best"):
            row["entry_" + kq] = ci([r["entry"][kq] for r in g])
        row["entry_best_rank_percentile"] = ci([r["entry"]["best_rank"] / r["entry"]["n_admitted_elig"]
                                                if r["entry"]["best_rank"] else None for r in g])
        if "conserved" in R and nm != "conserved":
            cm = [s for s in sd if s in R["conserved"]]
            row["minus_conserved_quality"] = ci([by[s]["p_sum"] / by[s]["n_sel"] - R["conserved"][s]["p_sum"] / R["conserved"][s]["n_sel"] for s in cm])
            row["minus_conserved_regret"] = ci([by[s]["regret"] / by[s]["n_sel"] - R["conserved"][s]["regret"] / R["conserved"][s]["n_sel"] for s in cm])
        res[nm] = row
    if "conserved" in res:
        res["stake_S"] = dict(res["conserved"], note="identical to the conserved run by construction: the stake does not enter the "
                              "ranking; a newcomer that does not post S = 100 is not listed, one that posts it has the conserved rank")
    return res, R


def checks(R1m, R1s, R3):
    out = {}
    try:
        m = json.load(open(os.path.join(ABM, "out", "raw_dyn_forest_main.json")))["runs"]
        for nm, rule, lam, R in (("conserved", "b", "main", R1m), ("twohop", "c", "main", R1m), ("geometric", "a", "main", R1m),
                                 ("conserved", "b", "timing_adjusted", R1s)):
            old = {x["seed"]: x for x in m if x["rule"] == rule and not x["attack"] and x["lam"] == lam}
            if nm in R:
                d = [abs(R[nm][s]["log_nested_delta"] - old[s]["q2_nested_delta"]) for s in R[nm] if s in old]
                d2 = [abs(R[nm][s]["log_auc_score"] - old[s]["q2_auc_standing"]) for s in R[nm] if s in old]
                out[f"b1_{nm}_{lam}_vs_raw_dyn_forest_main"] = dict(n=len(d), max_abs_diff_nested_delta=float(max(d)), max_abs_diff_auc=float(max(d2)))
    except Exception as e:
        out["b1_error"] = repr(e)
    try:
        q = json.load(open(os.path.join(ABM, "out", "raw_q3_strict.json")))["runs"]
        old = {x["seed"]: x for x in q if x["kind"] == "forest" and x["policy"] == "standing" and x["hscale"] == 1.0}
        if "conserved" in R3:
            c = R3["conserved"]
            out["b3_conserved_vs_raw_q3_strict"] = dict(
                n=len(c), max_abs_diff_regret=float(max(abs(c[s]["regret"] - sum(old[s]["regret"])) for s in c)),
                max_abs_diff_p_sum=float(max(abs(c[s]["p_sum"] - sum(old[s]["p_sum"])) for s in c)),
                max_abs_diff_best_rank_end=int(max(abs(c[s]["best_rank_end"] - old[s]["best_rank_end"]["200"]) for s in c)))
    except Exception as e:
        out["b3_error"] = repr(e)
    try:
        if PG1:
            m = json.load(open(os.path.join(ABM, "out", "raw_dyn_playground_main.json")))["runs"]
            old = {x["seed"]: x for x in m if x["rule"] == "b" and not x["attack"] and x["mode"] == "joint" and x["kappa"] == 0.0}
            c = PG1["conserved"]
            out["synthetic_b1_conserved_vs_raw_dyn_playground_main_joint_kappa0"] = dict(
                n=len(c), max_abs_diff_nested_delta=float(max(abs(c[s]["log_nested_delta"] - old[s]["q2_nested_delta"]) for s in c)))
        if PG3:
            q = json.load(open(os.path.join(ABM, "out", "raw_q3_strict.json")))["runs"]
            old = {x["seed"]: x for x in q if x["kind"] == "playground" and x["policy"] == "standing" and x["hscale"] == 1.0}
            c = PG3["conserved"]
            out["synthetic_b3_conserved_vs_raw_q3_strict"] = dict(
                n=len(c), max_abs_diff_regret=float(max(abs(c[s]["regret"] - sum(old[s]["regret"])) for s in c)),
                max_abs_diff_best_rank_end=int(max(abs(c[s]["best_rank_end"] - old[s]["best_rank_end"]["200"]) for s in c)))
    except Exception as e:
        out["synthetic_error"] = repr(e)
    return out


PG1, PG3 = {}, {}


def f3(x, sign=False):
    if x is None or not np.isfinite(x):
        return "n.r."
    s = f"{abs(x):.3f}"
    if s == "0.000":
        return s
    if sign:
        return ("+" if x >= 0 else "-") + s
    return ("-" if x < 0 else "") + s


def t3(x, sign=False):
    s = f3(x, sign)
    if s == "n.r.":
        return s
    return "$" + s.replace("-", "-") + "$" if (sign or s.startswith("-")) else s


def civ(c, sign=False, tex=False):
    if c is None or c["mean"] is None or not np.isfinite(c["mean"]):
        return "n.r."
    if tex:
        return f"{t3(c['mean'], sign)} {{\\scriptsize[${f3(c['lo'])}$, ${f3(c['hi'])}$]}}"
    return f"{f3(c['mean'], sign)} [{f3(c['lo'])}, {f3(c['hi'])}]"


def intc(x):
    return "n.r." if x is None or not np.isfinite(x) else f"{x:,.0f}"


def b3_table(b3, LB):
    L = []
    L += [f"### B3, psi = 1, no exploration, 200 rounds. {LB}", "",
          "| mechanism | shortlisted (seeds) | rank of best newcomer, round 200 | rank at entry | newcomer selections | quality | regret per selection | newcomer share of regret | newcomers admitted or scored > 0 at entry (of 10) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for nm in ORDER:
        if nm not in b3:
            continue
        r = b3[nm]
        L.append(f"| {NAME[nm]} | {r['shortlisted_seeds']} of {r['n_seeds']} | {intc(r['best_rank_end']['mean'])} | {intc(r['entry_best_rank']['mean'])} | {r['newcomer_selections']['mean']:,.1f} | {civ(r['quality'])} | {civ(r['regret_per_selection'])} | {civ(r['nc_attr_share'])} | {r['entry_newcomers_admitted']['mean']:.1f} / {r['entry_newcomers_positive_score']['mean']:.1f} |")
    L += ["", "Paired difference from conserved (same seeds): quality and regret per selection.", "", "| mechanism | quality | regret |", "|---|---|---|"]
    for nm in ORDER:
        if nm in b3 and "minus_conserved_quality" in b3[nm]:
            L.append(f"| {NAME[nm]} | {civ(b3[nm]['minus_conserved_quality'], True)} | {civ(b3[nm]['minus_conserved_regret'], True)} |")
    L.append("")
    return L


def main():
    global PG1, PG3
    b1m, R1m = agg_b1("main"); b1s, R1s = agg_b1("sens"); b3, R3 = agg_b3()
    b1p, PG1 = agg_b1("main", "pg_"); b3p, PG3 = agg_b3("pg_")
    res = dict(label=LABEL, world="forest",
               protocol_b1="scores frozen at round 30, labels = successes of rounds 30-44 under the mechanism's own selection; "
               "nested provider-grouped logistic model: log activity, log degree, log raw PageRank, plus log score; 20 seeds (0-19)",
               protocol_b3="q3_strict design, psi = 1, no exploration (X does not enter), 200 rounds, 10 seeds (0-9)",
               interval="95% percentile bootstrap over seeds, 2,000 resamples",
               b1_main_chi_0975=b1m, b1_sens_chi_062=b1s, b3=b3, checks=checks(R1m, R1s, R3),
               synthetic=dict(label="SYNTHETIC", note="synthetic graph, joint mass, kappa = 0 (no profile affinity in selection); "
                              "tr_open1, tr_open2 and sr_filter are not defined there", b1=b1p, b3=b3p),
               not_run=["X = 5 as a separate run (identical by construction with no exploration)",
                        "synthetic world: TrustRank with rule-admitted seeds and the SybilRank filter (seed rules are defined on forest facts)",
                        "synthetic world: profile-affinity selection (kappa = 5)"])
    with open(os.path.join(HERE, "results_scorecard.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)

    # ---------------- markdown tables ----------------
    L = []
    for title, b1, LB in (("B1, main calibration (chi = 0.975)", b1m, LABEL), ("B1, sensitivity calibration (chi = 0.62)", b1s, LABEL),
                          ("B1, synthetic graph (joint mass, kappa = 0)", b1p, "SYNTHETIC")):
        if not b1:
            continue
        L += [f"### {title}. {LB}", "",
              "| mechanism | seeds | AUC, logged | nested gain, logged | AUC, uniform exposure (per-intent mean) | AUC, uniform (pooled) | nested gain, uniform | matching quality | distinct providers in test |",
              "|---|---|---|---|---|---|---|---|---|"]
        for nm in ORDER:
            if nm not in b1:
                continue
            r = b1[nm]
            gain = "undefined (in the baseline set)" if nm == "raw" else civ(r["log_nested_delta"], True)
            ugain = "undefined" if nm == "raw" else civ(r["uni_nested_delta"], True)
            L.append(f"| {NAME[nm]} | {r['n_seeds']} | {civ(r['log_auc_score'])} | {gain} | {civ(r['uni_auc_per_intent'])} | {civ(r['uni_auc_pooled'])} | {ugain} | {civ(r['match_quality'])} | {intc(r['n_distinct_test']['mean'])} |")
        L += ["", "Paired difference from standing under conserved transport (same seeds):", "",
              "| mechanism | AUC, logged | nested gain, logged | AUC, uniform (per-intent) | nested gain, uniform |", "|---|---|---|---|---|"]
        for nm in ORDER:
            if nm in b1 and "minus_conserved_log_auc_score" in b1[nm]:
                r = b1[nm]
                L.append(f"| {NAME[nm]} | {civ(r['minus_conserved_log_auc_score'], True)} | {'undefined' if nm == 'raw' else civ(r['minus_conserved_log_nested_delta'], True)} | {civ(r['minus_conserved_uni_auc_per_intent'], True)} | {'undefined' if nm == 'raw' else civ(r['minus_conserved_uni_nested_delta'], True)} |")
        if "conserved" in b1:
            r = b1["conserved"]
            L += ["", f"Baseline features in the conserved run: logged AUC activity {f3(r['log_auc_activity']['mean'])}, degree {f3(r['log_auc_degree']['mean'])}, raw PageRank {f3(r['log_auc_raw']['mean'])}; "
                  f"uniform exposure (pooled) activity {f3(r['uni_auc_pooled_act']['mean'])}, degree {f3(r['uni_auc_pooled_deg']['mean'])}, raw PageRank {f3(r['uni_auc_pooled_raw']['mean'])}.", ""]
    for b3_, LB in ((b3, LABEL), (b3p, "SYNTHETIC")):
        if b3_:
            L += b3_table(b3_, LB)
    L += ["", "### Reproduction checks", "", "```", json.dumps(res["checks"], indent=1), "```", ""]
    open(os.path.join(HERE, "tables.md"), "w").write("\n".join(L))

    # ---------------- tex ----------------
    def b1cells(b1, nm, uni_gain=False):
        if nm not in b1:
            return ["n.r."] * (4 if uni_gain else 3)
        r = b1[nm]
        gain = "baseline" if nm == "raw" else civ(r["log_nested_delta"], True, True)
        c = [f3(r["log_auc_score"]["mean"]), gain, f3(r["uni_auc_per_intent"]["mean"])]
        if uni_gain:
            c.append("baseline" if nm == "raw" else civ(r["uni_nested_delta"], True, True))
        return c

    def b3cells(nm, b3=None):
        b3 = B3CUR[0] if b3 is None else b3
        if nm not in b3:
            return ["n.r.", "n.r."]
        r = b3[nm]
        return [f"{r['shortlisted_seeds']}", f3(r["nc_attr_share"]["mean"])]

    B3CUR = [b3]
    n1 = b1m.get("conserved", {}).get("n_seeds", 0); n3 = b3.get("conserved", {}).get("n_seeds", 0)
    T = [r"% snippet_scorecard.tex: generated by analyze_scorecard.py from results_scorecard.json. Replaces Table tab:scorecard.",
         r"\begin{table}[t]", r"\centering\small",
         r"\caption{Scorecard, simulation seeded by real data. B2 columns: least spend to the top 1\% in",
         r"price units; share of seeds in which a ring of ten enters the shortlist; $(p, \tau)$ cells of 42",
         r"with positive mean attack profit at $x = 10$; break-even detection probability at $\tau = 2$",
         r"(``none'': the attack pays at every $p$); share of honest providers delisted; matching quality for",
         r"honest requesters. B1, " + str(n1) + r" seeds, scores frozen at round 30, outcomes of rounds 30 to 44 under the",
         r"mechanism's own selection: held-out AUC of the score for logged interaction success; gain in AUC from",
         r"adding the score to activity, degree and raw PageRank, with 95\% interval; AUC of the score for true",
         r"success probability when all eligible providers are exposed uniformly (mean over intents), which has",
         r"no selection bias. B3, " + str(n3) + r" seeds, no exploration: seeds in which the best of ten strictly better",
         r"newcomers is shortlisted within 200 rounds; share of regret against the capacity-capped oracle that is",
         r"attributable to newcomers (lower bound). ``--'': not applicable; ``n.r.'': not run. $^\dagger$The ring never reaches",
         r"the shortlist; the positive cells are about two fraudulent interactions collected at no cost",
         r"through the harness's exploration of fresh providers. $^\ddagger$The review score ranks by observed",
         r"success, so its quality and its logged AUC are not comparable with the other rows. $^\S$By construction: every honest",
         r"incumbent stakes and the stake does not enter the ranking, so the run is that of row 1; a newcomer is",
         r"listed only if it posts $S$. $^\P$Over all providers that claim the intent, with the delisted ones scored zero; "
         + (f3(b1m["sr_filter"]["uni_auc_per_intent_admitted"]["mean"]) if "sr_filter" in b1m else "n.r.") + r" among admitted providers.}",
         r"\label{tab:scorecard}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{@{}lccccccccccc@{}}", r"\toprule",
         r" & \multicolumn{6}{c}{B2} & \multicolumn{3}{c}{B1} & \multicolumn{2}{c}{B3} \\",
         r"\cmidrule(lr){2-7}\cmidrule(lr){8-10}\cmidrule(l){11-12}",
         r"mechanism & cost, top 1\% & ring enters & cells & $p^*$, $\tau = 2$ & delisted & quality & AUC, logged & AUC gain & AUC, uniform exposure & shortlisted & newcomer regret share \\",
         r"\midrule"]
    for nm in ["conserved", "twohop", "geometric", "raw", "tr_fixed", "tr_open1", "tr_open2", "eigentrust", "sr_filter", "review", "stake_S", "stake_rank"]:
        c1 = b1cells(b1m, nm); c3 = b3cells(nm)
        if nm == "stake_S":
            c1 = [x + r"$^\S$" if x != "n.r." else x for x in c1]; c3 = [x + r"$^\S$" if x != "n.r." else x for x in c3]
        if nm == "review" and c1[0] != "n.r.":
            c1[0] += r"$^\ddagger$"
        if nm == "sr_filter" and c1[2] != "n.r.":
            c1[2] += r"$^\P$"
        T.append(f"{TEX[nm]} & {B2.get(nm, NR6)} & {' & '.join(c1)} & {' & '.join(c3)} \\\\")
    T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", "",
          r"\begin{table}[t]", r"\centering\small",
          r"\caption{B1 in simulation under the sensitivity calibration ($\chi = 0.62$), simulation seeded by real data, "
          + str(b1s.get("conserved", {}).get("n_seeds", 0)) + r" seeds. Columns as the B1 columns of Table~\ref{tab:scorecard}; the last column is the gain in AUC "
          r"from adding the score to the three baselines when the outcomes are drawn under uniform exposure of all eligible providers. "
          r"95\% intervals over seeds. Stake $S = 100$ with ranking by standing is row 1 by construction.}",
          r"\label{tab:scorecardsens}", r"\setlength{\tabcolsep}{4pt}",
          r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
          r"mechanism & AUC, logged & AUC gain, logged & AUC, uniform exposure & AUC gain, uniform exposure \\", r"\midrule"]
    for nm in ["conserved", "twohop", "geometric", "raw", "tr_fixed", "tr_open1", "tr_open2", "eigentrust", "sr_filter", "review", "stake_rank"]:
        T.append(f"{TEX[nm]} & {' & '.join(b1cells(b1s, nm, True))} \\\\")
    T += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    if b1p or b3p:
        B3CUR[0] = b3p
        T += [r"\begin{table}[t]", r"\centering\small",
              r"\caption{The B1 and B3 columns of Table~\ref{tab:scorecard} on the synthetic graph (joint seed mass, selection by score "
              r"without profile affinity), " + str(b1p.get("conserved", {}).get("n_seeds", 0)) + r" seeds for B1 and "
              + str(b3p.get("conserved", {}).get("n_seeds", 0)) + r" for B3. TrustRank with rule-admitted seeds and the SybilRank filter "
              r"are defined on the facts of the real data and are not run here. 95\% intervals over seeds.}",
              r"\label{tab:scorecardsyn}", r"\setlength{\tabcolsep}{4pt}",
              r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
              r" & \multicolumn{3}{c}{B1} & \multicolumn{2}{c}{B3} \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-6}",
              r"mechanism & AUC, logged & AUC gain & AUC, uniform exposure & shortlisted & newcomer regret share \\", r"\midrule"]
        for nm in ["conserved", "twohop", "geometric", "raw", "tr_fixed", "eigentrust", "review", "stake_rank"]:
            T.append(f"{TEX[nm]} & {' & '.join(b1cells(b1p, nm))} & {' & '.join(b3cells(nm))} \\\\")
        T += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    open(os.path.join(HERE, "snippet_scorecard.tex"), "w").write("\n".join(T))

    # ---------------- figure ----------------
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True); fig.subplots_adjust(wspace=0.08)
    names = [n for n in ORDER if n in b1m and n != "stake_S"]
    y = np.arange(len(names))[::-1]
    for ax, b1, ttl in ((axs[0], b1m, r"$\chi = 0.975$"), (axs[1], b1s, r"$\chi = 0.62$")):
        for key, mk, fc, lab in (("log_auc_score", "o", "black", "logged, own selection"), ("uni_auc_per_intent", "s", "white", "uniform exposure")):
            pts = [(b1[n][key]["mean"], b1[n][key]["lo"], b1[n][key]["hi"], yy) for n, yy in zip(names, y) if n in b1]
            if pts:
                m, lo, hi, yy = map(np.array, zip(*pts))
                ax.errorbar(m, yy, xerr=[m - lo, hi - m], fmt=mk, ms=4, mfc=fc, mec="black", ecolor="0.4", lw=0.8, capsize=2, label=lab)
        ax.axvline(0.5, color="0.6", lw=0.6, ls=":"); ax.set_xlabel("AUC of the frozen score, " + ttl)
    axs[0].set_yticks(y); axs[0].set_yticklabels([NAME[n] for n in names]); axs[1].legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.savefig(os.path.join(HERE, "fig_scorecard_b1.pdf"), bbox_inches="tight", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    print(open(os.path.join(HERE, "tables.md")).read())


if __name__ == "__main__":
    main()
