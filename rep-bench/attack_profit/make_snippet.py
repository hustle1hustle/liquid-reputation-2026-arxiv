"""A2 attack profit: writes snippet_profit.tex (booktabs tables) and summary.txt (numbers quoted in
RESULTS.md) from results_profit.json. Usage: python make_snippet.py
"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results_profit.json")))
PG = os.path.join(HERE, "results_profit_playground.json")
PGR = json.load(open(PG)) if os.path.exists(PG) else None

ROWS = [("conserved", "standing, conserved transport (hub ring)"), ("conserved_clique", "standing, conserved transport (clique ring)"),
        ("raw", "raw PageRank"), ("tr_fixed", "TrustRank, fixed trusted set"), ("tr_open1", "TrustRank, seeds: mass $\\geq 1$"),
        ("tr_open2", "TrustRank, seeds: mass $\\geq 2$"), ("eigentrust", "EigenTrust"), ("sr_filter", "SybilRank filter, then standing"),
        ("review_cw0.1", "review score, wash price $c_w = 0.1$"), ("review_cw1", "review score, $c_w = 1$"),
        ("review_cw10", "review score, $c_w = 10$"),
        ("stake_standing_S100", "stake $S = 100$, rank by standing"), ("stake_standing_S1000", "stake $S = 1{,}000$, rank by standing"),
        ("stake_rank_u100", "rank by stake, unit 100")]


def num(v, d=None):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    a = abs(v)
    if a < 5e-3:
        return "0"
    if d is None:
        d = 0 if a >= 100 else (1 if a >= 10 else 2)
    s = f"{v:,.{d}f}".replace(",", "{,}")
    return s.replace("-", "$-$")


def civ(c, d=None):
    return f"{num(c['mean'], d)} [{num(c['lo'], d)}, {num(c['hi'], d)}]"


def ps(row):
    if row["code"] == "pays_at_every_p":
        return "none"
    if row["code"] == "never_pays":
        return "never"
    return f"{row['p_star']:.2g}"


def refcell(res, key, tau, x=10, scope="ring", p=0.1):
    return [c for c in res["reference_cells"][key] if c["p"] == p and c["tau"] == tau and c["x"] == x and c["scope"] == scope][0]


def table_ref(res, label, tag, world):
    L = []
    L.append("\\begin{table}[t]\n\\centering\\small")
    L.append(f"\\caption{{{world}. Expected profit of acquire, exploit, exit at detection probability $p = 0.1$ and "
             "extraction $x = 10$ per fraudulent interaction, for revocation delays $\\tau \\in \\{0, 2, 10\\}$ rounds: ring of "
             "$m = 10$ identities, $g = 10$ free attack edges, detection of one member revokes the ring, no round-tripping "
             f"and no resale ($\\phi = 1$), 40-round horizon; mean and 95\\% interval over {res['n_seeds']} seeds. $C$: acquisition "
             "spend in price units ($c_{\\mathrm{low}} = c_{\\mathrm{social}} = 10$). Return: profit over attack spend at "
             "$\\tau = 2$ (``--'' where nothing is spent). Stake rows add the expected forfeited stake to the spend.}")
    L.append(f"\\label{{{tag}}}\n\\setlength{{\\tabcolsep}}{{3pt}}")
    L.append("\\begin{tabular}{@{}lcccccc@{}}\n\\toprule")
    L.append("mechanism & $C$ & fraud count, $\\tau = 2$ & profit, $\\tau = 0$ & profit, $\\tau = 2$ & profit, $\\tau = 10$ & return \\\\\n\\midrule")
    for key, name in ROWS:
        if key not in res["reference_cells"]:
            continue
        c0, c2, c10 = (refcell(res, key, t) for t in (0, 2, 10))
        ret = c2["return_on_spend"]
        L.append(f"{name} & {civ(c2['acquisition_cost'])} & {civ(c2['extraction_count'])} & {civ(c0['profit'])} & {civ(c2['profit'])} & "
                 f"{civ(c10['profit'])} & {num(ret, 1) if ret is not None else '--'} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    return "\n".join(L)


def table_cmp(res, label, tag, world):
    cf = res["configs"]; hs = res["honest_side"]
    run_of = {"conserved": "conserved_g10", "conserved_clique": "conserved_clique_g10", "raw": "raw", "tr_fixed": "tr_fixed",
              "tr_open1": "tr_open1", "tr_open2": "tr_open2", "eigentrust": "eigentrust", "sr_filter": "sr_filter",
              "review_cw1": "review", "stake_standing_S100": "conserved_g10", "stake_rank_u100": "stake_rank"}
    L = []
    L.append("\\begin{table}[t]\n\\centering\\small")
    L.append(f"\\caption{{{world}. The same attacker under each mechanism: ring of $m = 10$, $g = 10$ free attack edges, "
             f"{res['n_seeds']} seeds. Entry: share of seeds in which the ring attacks and its best member is in the shortlist (rank 20 or better) at entry; cost: "
             "least spend to the shortlist and to the top 1\\% where reachable. Selections: fraudulent selections per round in the "
             "first and last ten of 40 rounds. Cells: $(p, \\tau)$ cells of 42 with positive mean profit at $x = 1 / 10 / 100$. "
             "$p^*$: break-even detection probability at $\\tau = 0 / 2 / 10$, $x = 10$ (``none'': the attack pays at every $p$; ``never'': it pays at no $p \\geq 0.001$). "
             "Unrankable: share of honest providers scored zero or not admitted. Quality: mean true success probability of "
             "interactions served by honest providers.}")
    L.append(f"\\label{{{tag}}}\n\\setlength{{\\tabcolsep}}{{2.5pt}}")
    L.append("\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule")
    L.append("mechanism & entry & cost, top 20 & cost, top 1\\% & selections & cells & $p^*$ & unrankable & quality \\\\\n\\midrule")
    for key, name in ROWS:
        if key not in res["surfaces"] or key not in run_of:
            continue
        lab = [m["config"] for m in res["mechanisms"] if m["key"] == key][0]
        d = cf[f"{lab}|m=10"]; st = d["static"]
        def cst(nm):
            if nm not in st:
                return "0" if lab in ("review", "stake_rank") else "--"
            s = st[nm]
            if s["cost"] is None:
                return "--"
            return f"{num(s['cost']['mean'])} ({100 * s['share_reachable']:.0f}\\%)"
        ent = f"{100 * d['share_shortlisted_entry']:.0f}\\%"
        sel = f"{num(d['sel_per_round_first10']['mean'], 1)} / {num(d['sel_per_round_last10']['mean'], 1)}"
        cells = " / ".join(str(res["surfaces"][key][str(x)]["n_cells_profitable"]) for x in (1, 10, 100))
        be = {r["tau"]: r for r in res["breakeven"][key]["10"]["fine"]}
        pst = " / ".join(ps(be[t]) for t in (0, 2, 10))
        h = hs[run_of[key]]
        L.append(f"{name} & {ent} & {cst('top20')} & {cst('top1pct')} & {sel} & {cells} & {pst} & "
                 f"{100 * h['honest_zero_share']['mean']:.1f}\\% & {h['honest_quality']['mean']:.3f} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    return "\n".join(L)


def table_sens(res, tag, world):
    s = res["sensitivity_conserved"]
    L = []
    L.append("\\begin{table}[t]\n\\centering\\small")
    L.append(f"\\caption{{{world}. Conserved transport: sensitivity of the break-even detection probability $p^*$ ($x = 10$) and of "
             "the number of profitable $(p, \\tau)$ cells (of 42, at $x = 1 / 10 / 100$) to the share $\\phi = (1-\\rho)(1-\\sigma)$ of "
             "the acquisition spend that stays sunk ($\\rho$: recovered by round-tripping; $\\sigma$: recovered by resale or reuse "
             "of the facts after exit), to the ring size $m$ and to the number $g$ of free attack edges. Hub ring, entry at rank 3, "
             f"ring-wide revocation unless stated; {res['n_seeds']} seeds.}}")
    L.append(f"\\label{{{tag}}}\n\\setlength{{\\tabcolsep}}{{4pt}}")
    L.append("\\begin{tabular}{@{}lcccc@{}}\n\\toprule")
    L.append(" & \\multicolumn{3}{c}{$p^*$ at $x = 10$} & profitable cells \\\\\n\\cmidrule(lr){2-4}")
    L.append("setting & $\\tau = 0$ & $\\tau = 2$ & $\\tau = 10$ & $x = 1 / 10 / 100$ \\\\\n\\midrule")
    def row(name, b):
        be = {r["tau"]: r for r in b["10"]["p_star"]}
        cells = " / ".join(str(b[str(x)]["n_cells_profitable"]) for x in (1, 10, 100))
        L.append(f"{name} & {ps(be[0])} & {ps(be[2])} & {ps(be[10])} & {cells} \\\\")
    for r_, s_ in ((0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5), (0.9, 0), (0.9, 0.5), (0.9, 0.9)):
        b = s["rho_sigma"][f"rho={r_},sigma={s_}"]
        row(f"$\\rho = {r_}$, $\\sigma = {s_}$ ($\\phi = {b['phi']:.2g}$)", b)
    L.append("\\addlinespace")
    for m in (1, 3, 10, 30):
        row(f"$m = {m}$", s["m"][str(m)])
    if s.get("m_clique"):
        for m in (3, 10, 30):
            row(f"$m = {m}$, clique ring", s["m_clique"][str(m)])
    L.append("\\addlinespace")
    for g in ("0", "10", "100"):
        if g in s["g"]:
            row(f"$g = {g}$", s["g"][g])
    row("entry at rank 20", s["target"]["rank20"])
    row("member-only revocation, $m = 10$", s["m_member_scope"]["10"])
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    return "\n".join(L)


def summary(res, f):
    P = lambda *a: print(*a, file=f)
    P("=====", res["kind"], res["label"], res["n_seeds"], "seeds")
    P("--- configs (m=10)")
    for k, d in res["configs"].items():
        st = {a: (None if b["cost"] is None else round(b["cost"]["mean"], 1), round(b["share_reachable"], 2), round(b["share_free"], 2)) for a, b in d["static"].items()}
        P(f"{k:34s} g={d['g']:3d} C={civ(d['cost'])} attack={d['share_attacking']:.2f} rank_med={d['rank_best_median']} "
          f"sel f10={d['sel_per_round_first10']['mean']:.2f} l10={d['sel_per_round_last10']['mean']:.2f} all={civ(d['sel_per_round'])} hub={d['hub_share']:.2f} "
          f"listed={d['n_listed']:.1f} static(cost,reach,free)={st}")
    P("--- reference cells p=0.1, x=10 (ring scope): tau, C, count, profit, frac seeds profitable, return, rounds, profit/round repeat")
    for key in res["reference_cells"]:
        for c in res["reference_cells"][key]:
            if c["x"] in (1, 10, 100):
                P(f"{key:22s} tau={c['tau']:2d} x={c['x']:3d} {c['scope']:6s} C={c['acquisition_cost']['mean']:.1f} n={civ(c['extraction_count'])} "
                  f"wash={c['wash_cost']['mean']:.1f} stake={c['stake_forfeited']['mean']:.1f} profit={civ(c['profit'])} frac={c['frac_seeds_profitable']:.2f} "
                  f"ret={c['return_on_spend']} rounds={c['rounds_to_exit']['mean']:.2f} rate={c['profit_per_round_repeat_ratio_of_means']}")
    P("--- break-even p*(tau) fine grid and cells profitable")
    for key in res["breakeven"]:
        for x in ("1", "10", "100"):
            P(f"{key:22s} x={x:3s} ring: {[ps(r) for r in res['breakeven'][key][x]['fine']]} member: {[ps(r) for r in res['breakeven'][key][x]['member_scope_fine']]} "
              f"cells={res['surfaces'][key][x]['n_cells_profitable']}/42")
    P("--- sensitivity conserved")
    s = res["sensitivity_conserved"]
    for grp in ("phi", "rho_sigma", "m", "m_clique", "m_member_scope", "m_clique_member_scope", "g", "g100_edge_price", "target"):
        if not s.get(grp):
            continue
        for k, b in s[grp].items():
            for x in ("1", "10", "100"):
                P(f"{grp:22s} {k:22s} x={x:3s} p*={[ps(r) for r in b[x]['p_star']]} cells={b[x]['n_cells_profitable']}/42 "
                  f"ref={ {a: round(c['mean'], 1) for a, c in b[x]['profit_ref'].items()} }")
    P("--- conserved profitable cells, phi=1, m=10, g=10")
    for x in ("1", "10", "100"):
        P(x, s["phi"]["1"][x]["profitable_cells"])
    P("--- m x phi cells profitable (x=1/10/100)")
    for k, b in s["m_x_phi"].items():
        P(k, [b[x]["n_cells_profitable"] for x in ("1", "10", "100")])
    P("--- all configs, plain profit (no wash price, no stake): cells profitable by m, x")
    for l, d in res["all_configs_no_stake_no_wash_cost"].items():
        P(f"{l:24s}", {m: [d[m][x]["n_cells_profitable"] for x in ("1", "10", "100")] for m in d},
          "ref p=.1,tau=2,x=10:", {m: round(d[m]["10"]["profit_ref"]["p=0.1,tau=2"]["mean"], 1) for m in d})
    if "review_wash" in res:
        P("--- review wash")
        for k, d in res["review_wash"].items():
            P(k, {a: (round(b, 3) if isinstance(b, float) else round(b["mean"], 1)) for a, b in d.items()})
    P("--- stake S*")
    for nm, d in res["stake"].items():
        for k, v in d.items():
            P(nm, k, "max", None if v["S_star_max_over_grid"] is None else round(v["S_star_max_over_grid"], 1),
              "ref", {a: round(b, 1) for a, b in v["S_star_ref"].items()}, "listed", v.get("n_listed"), "level", v.get("stake_level_units"))
    P("--- honest side")
    for k, d in res["honest_side"].items():
        P(f"{k:22s} zero={civ(d['honest_zero_share'], 3)} quality={civ(d['honest_quality'], 3)} ringshare={d['ring_share_of_interactions']['mean']:.3f} "
          f"stake_total={d['stake_total_units']['mean']:.0f} sr_seeds={d['n_sr_seeds']['mean']:.0f} N={d['n_providers']} sec={d['seconds']:.0f}")
    if "validation_and_reentry" in res:
        P("--- validation V1 and re-entry V2 (p=0.1)")
        for v in res["validation_and_reentry"]:
            re = v["reenter"]
            P(f"m={v['m']} tau={v['tau']} {v['scope']:6s} in-loop n={civ(v['in_loop_extraction_count'])} pred n={civ(v['predicted_extraction_count'])} "
              f"in-loop profit x10={civ(v['in_loop_profit_x10'])} pred={civ(v['predicted_profit_x10'])} cost in-loop={v['in_loop_cost']['mean']:.0f} pred={v['predicted_cost']['mean']:.0f}")
            P(f"      reenter: sel40={civ(re['selections_40_rounds'])} spend40={civ(re['spend_40_rounds'])} first={re['first_purchase']['mean']:.0f} rev={civ(re['revocations'])} "
              f"rate x1={civ(re['profit_per_round_x1'])} x10={civ(re['profit_per_round_x10'])} x100={civ(re['profit_per_round_x100'])} renewal_pred_x10={re['renewal_prediction_ring_scope_x10']:.1f} "
              f"oneshot/40={re['one_shot_profit_x10_spread_over_40_rounds']:.1f}")
    if "paper_q4_configuration" in res:
        P("--- paper Q4 configuration recomputed from raw_dyn_q4.json")
        for kind, o in res["paper_q4_configuration"].items():
            P(kind, o["label"], "C", civ(o["C"]), "max rel dev vs results_q4", round(o["max_rel_dev_extraction_vs_results_q4"], 4))
            for k, d in o["phi"].items():
                for x in ("1", "10", "100"):
                    P(f"   phi={k:5s} x={x:3s} cells={d[x]['n_cells_profitable']}/42 p*={[ps(r) for r in d[x]['p_star']]} "
                      f"ref={ {a: round(c['mean'], 1) for a, c in d[x]['profit_ref'].items()} } rate={ {a: round(c, 1) for a, c in d[x]['profit_per_round_repeat_ref'].items()} }")


if __name__ == "__main__":
    W1 = "Simulation seeded by real data"
    parts = ["% snippet_profit.tex: attack profit (acquire, exploit, exit). Generated by make_snippet.py from results_profit.json.",
             "% Figures: figures/profit_surfaces_forest.pdf, figures/breakeven_forest.pdf, figures/sensitivity_conserved_forest.pdf.",
             table_ref(R, "forest", "tab:profitref", W1), "", table_cmp(R, "forest", "tab:profitmech", W1), "",
             table_sens(R, "tab:profitsens", W1)]
    if PGR:
        parts += ["", table_ref(PGR, "playground", "tab:profitrefsyn", "Synthetic"), "", table_cmp(PGR, "playground", "tab:profitmechsyn", "Synthetic")]
    with open(os.path.join(HERE, "snippet_profit.tex"), "w") as f:
        f.write("\n".join(parts) + "\n")
    with open(os.path.join(HERE, "summary.txt"), "w") as f:
        summary(R, f)
        if PGR:
            summary(PGR, f)
    print("wrote snippet_profit.tex and summary.txt")
