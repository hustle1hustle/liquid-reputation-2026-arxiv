"""A8: snippet_milk.tex from results_xc.json and results_milk.json. Usage: python make_snippet.py"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))


def num(v, sig=3):
    if v is None:
        return "--"
    if v != v:
        return "--"
    a = abs(v)
    if a == 0:
        s = "0"
    elif a >= 1000:
        s = f"{a:,.0f}".replace(",", "{,}")
    elif a >= 100:
        s = f"{a:.0f}"
    elif a >= 10:
        s = f"{a:.1f}"
    elif a >= 1:
        s = f"{a:.2f}"
    else:
        s = f"{a:.{sig}g}"
        if "e" in s:
            s = f"{a:.4f}"
    return ("$-$" if v < 0 and s != "0" else "") + s


def ci(d, with_ci=True):
    if d is None:
        return "--"
    if not with_ci:
        return num(d["mean"])
    hi = num(d["hi"]) if d.get("hi") is not None else r"$\infty$"
    return f"{num(d['mean'])} [{num(d['lo'])}, {hi}]"


def rstar(v, with_ci=True):
    if v["code"] == "never_pays":
        return "never"
    if v["code"] == "pays_at_every_r":
        return "0"
    return ci(v["r_star"], with_ci)


ROWS_A = [("conserved", "standing, conserved (hub ring)"), ("conserved_clique", "standing, conserved (clique ring)"), ("raw", "raw PageRank"),
          ("tr_fixed", "TrustRank, fixed set"), ("tr_open1", r"TrustRank, seeds: mass $\geq 1$"), ("tr_open2", r"TrustRank, seeds: mass $\geq 2$"),
          ("eigentrust", "EigenTrust, fixed set"), ("sr_filter", "SybilRank filter, then standing"),
          ("review_cw0.01", "review score, $c_w/c = 0.01$"), ("review_cw0.1", "review score, $c_w/c = 0.1$"),
          ("beta_cw0.01", "Beta reputation, $c_w/c = 0.01$"), ("beta_cw0.1", "Beta reputation, $c_w/c = 0.1$"),
          ("stake_S10", "stake $S/c = 10$, standing"), ("stake_S100", "stake $S/c = 100$, standing"),
          ("stake_rank_u10", "rank by stake, unit$/c = 10$")]


def table_a(X):
    M = X["mechanisms"]; L = []
    L.append(r"\begin{table}[t]" + "\n" + r"\centering\small")
    L.append(r"\caption{Simulation seeded by real data. The reference cells of Table~\ref{tab:profitref} on the axis $r = x/c$, the extraction per "
             r"fraudulent interaction over the price of one fact, so that no price level is assumed. $C/c$: acquisition spend in units of the price $c$ of the low-bucket fact (about nine tenths of it buys upper-bucket facts at $10c$). "
             r"$r^*$: least ratio at which the mean profit is zero at $p = 0.1$ and the stated revocation delay (ratio of seed means, 95\% "
             r"bootstrap interval over 20 seeds); the mechanism deters for $r \le r^*$, ``0'' means the attack pays at every $r > 0$ because "
             r"nothing is spent, ``never'' that no fraud is completed. $\mathbb{E}[N_{\mathrm{fraud}}]$: expected fraudulent interactions "
             r"before revocation at $\tau = 2$. Margin: profit per unit extracted, $\Pi / (x\,\mathbb{E}[N_{\mathrm{fraud}}]) = 1 - r^*/r$, at "
             r"$\tau = 2$ and $r = 0.1 / 1 / 10$. Return: profit over spend, $r/r^* - 1$, at $\tau = 2$ and $r = 1$. $\Pi/c$: mean profit in "
             r"units of $c$ at $\tau = 2$, $r = 1$. The paper's $x = 1, 10, 100$ at $c = 10$ are $r = 0.1, 1, 10$. The spend is linear in $c$ for the "
             r"rows that buy facts, with the upper-bucket fact held at $10c$; the wash price $c_w$, the stake $S$ and the stake unit are "
             r"separate prices and enter as $c_w/c$, $S/c$ and unit$/c$. Ring of $M = 10$, ring-wide revocation, $\phi = 1$, 40 rounds.}")
    L.append(r"\label{tab:profitratio}" + "\n" + r"\setlength{\tabcolsep}{2.5pt}" + "\n" + r"\resizebox{\textwidth}{!}{%")
    L.append(r"\begin{tabular}{@{}lcccccccc@{}}" + "\n" + r"\toprule")
    L.append(r"mechanism & $C/c$ & $r^*$, $\tau = 0$ & $r^*$, $\tau = 2$ & $r^*$, $\tau = 10$ & $\mathbb{E}[N_{\mathrm{fraud}}]$ & margin, $r = 0.1 / 1 / 10$ & return & $\Pi/c$ \\")
    L.append(r"\midrule")
    for k, nm in ROWS_A:
        if k not in M:
            continue
        o = M[k]; mg = {(g["tau"], g["r"]): g for g in o["magnitudes"]}
        marg = " / ".join(num(mg[(2, r)]["profit_per_unit_extracted"]["mean"]) if mg[(2, r)]["profit_per_unit_extracted"] else "--" for r in (0.1, 1.0, 10.0))
        ret = mg[(2, 1.0)]["return_on_spend"]
        L.append(" & ".join([nm, ci(o["C_over_c"]) if o["C_over_c"]["mean"] > 0 else "0",
                             rstar(o["r_star"]["p=0.1,tau=0"]), rstar(o["r_star"]["p=0.1,tau=2"]), rstar(o["r_star"]["p=0.1,tau=10"]),
                             ci(mg[(2, 1.0)]["expected_frauds"]), marg, num(ret["mean"]) if ret else "--", ci(mg[(2, 1.0)]["profit_over_c"])]) + r" \\")
    L.append(r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n" + r"\end{table}")
    return "\n".join(L)


ROWS_B = [("conserved", "standing, conserved"), ("stake_S10", "stake $S/c = 10$, standing"), ("review_cw0.01", "review score, $c_w/c = 0.01$"),
          ("beta_cw0.01", "Beta reputation, $c_w/c = 0.01$"), ("review_nw_cw0.01", "review score, no wash while building"),
          ("beta_nw_cw0.01", "Beta reputation, no wash while building"), ("tr_fixed", "TrustRank, fixed set"), ("sr_filter", "SybilRank filter, then standing")]


def cell(d, kh, p=0.1, tau=2, r=1.0):
    return [c for c in d["cells"] if (c["kh_over_c"], c["p"], c["tau"], c["r"]) == (kh, p, tau, r)][0]


def table_b1(Mk):
    V = Mk["variants"]; L = []
    L.append(r"\begin{table}[t]" + "\n" + r"\centering\small")
    L.append(r"\caption{Simulation seeded by real data. Build-then-milk attacker: the ring of $M = 10$ with $g = 10$ attack edges enters at "
             r"round 10 with the least-cost purchase, serves honestly for $h$ rounds at success probability $q_h = 0.9$, then defects at full "
             r"rate. Rank: median rank of its best member at the round of defection (``--'': not listed). Selections: fraudulent selections "
             r"per round over the first ten rounds after defection, mean and 95\% interval over 20 seeds. Under the review score and the Beta "
             r"reputation (successes and counts decayed with a half-life of 20 rounds, $a = b = 1$) the ring buys wash reviews to hold rank "
             r"20, also while building unless stated. Stake rows share the trajectories of the standing row.}")
    L.append(r"\label{tab:milksel}" + "\n" + r"\setlength{\tabcolsep}{3pt}" + "\n" + r"\resizebox{\textwidth}{!}{%")
    L.append(r"\begin{tabular}{@{}lcccccc@{}}" + "\n" + r"\toprule")
    L.append(r" & \multicolumn{2}{c}{$h = 0$} & \multicolumn{2}{c}{$h = 20$} & \multicolumn{2}{c}{$h = 50$} \\" + "\n" + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    L.append(r"mechanism & rank & selections & rank & selections & rank & selections \\" + "\n" + r"\midrule")
    for k, nm in ROWS_B:
        if k not in V or k == "stake_S10":
            continue
        row = [nm]
        for c in ("h=0,qh=None", "h=20,qh=0.9", "h=50,qh=0.9"):
            d = V[k]["configs"][c]
            row += [f"{d['rank_at_defection_median']:g}" if d["rank_at_defection_median"] else "--", ci(d["fraud_selections_per_round_first10"])]
        L.append(" & ".join(row) + r" \\")
    L.append(r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n" + r"\end{table}")
    return "\n".join(L)


def table_b2(Mk):
    V = Mk["variants"]; L = []
    L.append(r"\begin{table}[t]" + "\n" + r"\centering\small")
    L.append(r"\caption{Simulation seeded by real data. Expected profit of the build-then-milk attacker in units of $c$, $\Pi/c$, at $p = 0.1$, "
             r"$\tau = 2$, $r = x/c = 1$, ring-wide revocation, 40 rounds after defection; mean and 95\% interval over 20 seeds. Detection "
             r"applies to fraudulent interactions only. $k_h$: cost of one honest interaction, which earns nothing here; $k_h/c = 0.1$ is one "
             r"price unit at $c = 10$. $q_h$: success probability of the ring's honest service. The $h = 0$ column is the attacker of "
             r"Table~\ref{tab:profitref} in a fresh run. The acquisition spend is the per-seed mean over the eight rings of a run for every $h$, "
             r"since the purchase precedes the build.}")
    L.append(r"\label{tab:milkprofit}" + "\n" + r"\setlength{\tabcolsep}{3pt}" + "\n" + r"\resizebox{\textwidth}{!}{%")
    L.append(r"\begin{tabular}{@{}llccccc@{}}" + "\n" + r"\toprule")
    L.append(r" & & $h = 0$ & \multicolumn{2}{c}{$h = 20$} & \multicolumn{2}{c}{$h = 50$} \\" + "\n" + r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    L.append(r"mechanism & $q_h$ & & $k_h = 0$ & $k_h/c = 0.1$ & $k_h = 0$ & $k_h/c = 0.1$ \\" + "\n" + r"\midrule")
    for k, nm in ROWS_B:
        if k not in V:
            continue
        for q in (0.9, 0.5):
            row = [nm if q == 0.9 else "", f"{q:g}", ci(cell(V[k]["configs"]["h=0,qh=None"], 0.0)["profit_over_c"]) if q == 0.9 else ""]
            for h in (20, 50):
                d = V[k]["configs"][f"h={h},qh={q}"]
                row += [ci(cell(d, 0.0)["profit_over_c"]), ci(cell(d, 0.1)["profit_over_c"])]
            L.append(" & ".join(row) + r" \\")
    L.append(r"\bottomrule" + "\n" + r"\end{tabular}}" + "\n" + r"\end{table}")
    return "\n".join(L)


def table_beta(X):
    b = X.get("beta_a2_comparison")
    if not b:
        return ""
    L = ["% Row for the mechanism comparison table (tab:profitmech / tab:profitref): Beta reputation at h = 0, A2's review protocol (g = 0, hold rank 20).",
         "% mechanism & C & Pi tau=0 & Pi tau=2 & Pi tau=10 (x = 10, p = 0.1, A2 price units) & cells x = 1 / 10 / 100 & delisted & quality"]
    for nm, lab in (("c_w/c=0.01", "$c_w = 0.1$"), ("c_w/c=0.1", "$c_w = 1$")):
        v = b[nm]; pr = v["profit_p01_x10_a2_units"]
        cells = " / ".join(str(v["cells_positive_of_42"][f"x={x}"]) for x in (1, 10, 100))
        ps2 = [e for e in v["p_star"]["x=10"] if e["tau"] == 2][0]
        pst = "none" if ps2["code"] == "pays_at_every_p" else "never" if ps2["code"] == "never_pays" else num(ps2["p_star"])
        L.append(f"Beta reputation, {lab} & 0 & {num(pr['tau=0']['mean'])} & {ci(pr['tau=2'])} & {num(pr['tau=10']['mean'])} & {cells} & "
                 f"{100 * b['honest_delisted_share']['mean']:.1f}\\% & {b['honest_quality']['mean']:.3f} \\\\")
        L.append(f"% entry share {100 * b['entry_share']:.0f}\\%, selections first/last ten rounds {b['sel_first10']:.1f} / {b['sel_last10']:.1f}, p* at tau = 2 (x = 10): {pst}")
    return "\n".join(L)


if __name__ == "__main__":
    X = json.load(open(os.path.join(HERE, "results_xc.json"))); Mk = json.load(open(os.path.join(HERE, "results_milk.json")))
    out = ["% snippet_milk.tex: A8. Generated by make_snippet.py from results_xc.json and results_milk.json.",
           "% All numbers: SIMULATION SEEDED BY REAL DATA (forest world), 20 seeds.",
           "% Figures: figures/rstar_tau_p01.pdf, figures/pstar_r_tau2.pdf, figures/milk_selections.pdf.", "",
           "% (a) r*(tau) and profit per unit extracted, to stand beside tab:profitref", table_a(X), "",
           "% (b) build-then-milk attacker", table_b1(Mk), "", table_b2(Mk), "", table_beta(X), ""]
    open(os.path.join(HERE, "snippet_milk.tex"), "w").write("\n".join(out))
    print("snippet written")
