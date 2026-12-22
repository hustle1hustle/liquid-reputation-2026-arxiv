"""Build the paper's figures from the repository's committed result files. Every plotted number
is read from a JSON file below; the only computed curve is the closed-form attack credit, which is
checked against the tabulated simulation values. The simulation figures read the aggregated out/*.json of the agent-based model.

usage: .venv/bin/python paper-short/make_paper_figures.py      (writes paper-short/figures/*.pdf)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "figures"
FAN = REPO / "tasks" / "real_fanout"


def _env_dir(name: str) -> Path | None:
    """Optional aggregate directory. Unset or missing means the figures that need it are skipped."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


# Optional aggregates that are not shipped. Set COA_DIR or ABM_DIR to a directory to draw those figures.
COA = _env_dir("COA_DIR")
ABM = _env_dir("ABM_DIR")

# Okabe-Ito, readable in grey scale and for common colour-vision deficiencies.
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
     "purple": "#CC79A7", "sky": "#56B4E9", "grey": "#666666", "black": "#000000"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5,
})


def load(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- R1: predictive lift
def fig_r1() -> None:
    main = load(FAN / "results.json")["cutoffs"]
    snap = load(FAN / "results_snapshot_att.json")["cutoffs"]["2026-W39"]
    dsnap = load(FAN / "results_dated_snapshot_att.json")["cutoffs"]["2026-W39"]
    conf = load(FAN / "results_confound_check.json")["cutoffs"]
    cuts = ["2026-W38", "2026-W39", "2026-W40"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.3), gridspec_kw={"width_ratios": [1.0, 1.35, 0.8]})

    # (a) test AUC of every scorer, dated users, per cut-off.
    ax = axes[0]
    scorers = [
        ("label_propagation", "label propagation", C["grey"]),
        ("recency_diffusion", "recency diffusion", C["sky"]),
        ("pref_attachment", "pref. attachment", C["purple"]),
        ("out_degree", "invites so far", C["black"]),
        ("sign_mlp", "SIGN MLP", C["sky"]),
        ("deepwalk_netmf", "NetMF + activity", C["purple"]),
        ("ppr_attested_teleport", "PPR, attested teleport", C["orange"]),
        ("activity|logreg", "activity", C["green"]),
        ("activity+engagement|logreg", "+ engagement", C["blue"]),
        ("activity+engagement+att|logreg", "+ attested profile", C["red"]),
    ]
    off = {c: (i - 1) * 0.22 for i, c in enumerate(cuts)}
    marks = {"2026-W38": "o", "2026-W39": "s", "2026-W40": "^"}
    for y, (k, _, col) in enumerate(scorers):
        for c in cuts:
            v = main[c]["scorers"][k]["auc"]
            ax.errorbar(v["mean"], y + off[c], xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]],
                        fmt=marks[c], ms=3, color=col, elinewidth=0.7, capsize=0)
    ax.axvline(0.5, color=C["grey"], lw=0.7, ls=":")
    ax.set_yticks(range(len(scorers)))
    ax.set_yticklabels([s[1] for s in scorers])
    ax.set_xlim(0.3, 1.0)
    ax.set_xlabel("test AUC, 95% corrected resampled t")
    ax.set_title("(a) dated users, logistic nested models")
    for c in cuts:
        ax.plot([], [], marks[c], color=C["black"], ms=3, label=c.replace("2026-", ""))
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2)
    ax.grid(axis="y", visible=False)

    # (b), (c) lift of the attested profile, AUC and AP.
    rows = []  # (label, dict with auc/ap, colour, marker)
    for c in cuts:
        for m, mk in (("logreg", "o"), ("gbt", "D")):
            rows.append((f"{c.replace('2026-', '')} {'logistic' if m == 'logreg' else 'trees'}",
                         main[c]["lift_att_over_engagement"][m], C["blue"], mk))
    rows.append(("all users, export-time profile, W39*",
                 snap["lift_att_over_best_without_att"]["logreg"], C["red"], "o"))
    rows.append(("dated users, export-time profile, W39",
                 dsnap["lift_att_over_engagement"]["logreg"], C["green"], "o"))
    for c in cuts:
        rows.append((f"all users, Telegram-linked control, {c.replace('2026-', '')}",
                     conf[c]["lift_att_over_engagement"]["logreg"], C["orange"], "o"))
    ys = list(range(len(rows)))[::-1]
    for ax, met, title in ((axes[1], "auc", "(b) lift of attested profile, AUC"),
                           (axes[2], "ap", "(c) lift of attested profile, AP")):
        for y, (_, d, col, mk) in zip(ys, rows):
            v = d[met]
            ax.errorbar(v["mean"], y, xerr=[[v["mean"] - v["lo"]], [v["hi"] - v["mean"]]],
                        fmt=mk, ms=3, color=col, elinewidth=0.8, capsize=1.5)
        ax.axvline(0, color=C["black"], lw=0.7)
        ax.axhline(len(rows) - 6 - 0.5, color=C["grey"], lw=0.5, ls="--")
        ax.set_title(title)
        ax.set_yticks(ys)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticklabels([r[0] for r in rows], fontsize=6)
    axes[2].set_yticklabels([])
    axes[1].set_xlabel("AUC lift")
    axes[2].set_xlabel("AP lift")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "r1_lift.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- R5: one-hop transmission
def fig_r5_one_hop() -> None:
    if COA is None:
        print("skip r5_one_hop: COA_DIR is unset or not a directory")
        return
    dec = load(COA / "delegation" / "decay_results.json")
    g1 = load(COA / "review-ma" / "checks_results.json")["g1_scale"]
    sm = load(COA / "valko-spectral" / "smoothness.json")
    ce = load(COA / "refute-ml" / "r_f2.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # (a) child rate difference P(child | parent = 1) - P(child | parent = 0), first generation.
    ax = axes[0]
    sigs = [("paid", "fees", "payment"), ("onchain", "att_onchain", "on-chain attested"),
            ("trading", "att_trading", "trading attested")]
    for y, (k, gk, lab) in enumerate(sigs[::-1]):
        a = dec[k]["all"]
        d, lo, hi = a["diff"][0], a["diff_ci95_cluster"][0][0], a["diff_ci95_cluster"][1][0]
        assert abs(d - g1[gk]["diff"]) < 1e-3
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", ms=4, color=C["blue"], elinewidth=0.9,
                    capsize=2)
        nl = a["nulls"]["N1_within_tree"]["mean"][0]
        ax.plot(nl, y, marker="|", ms=9, mew=1.4, color=C["red"], lw=0)
        ax.text(0.98, y + 0.18, f"RR {g1[gk]['rr']:.2f}", ha="right", va="bottom", fontsize=6.5,
                transform=ax.get_yaxis_transform())
    ax.plot([], [], "o", color=C["blue"], ms=4, label="observed, 95% lineage bootstrap")
    ax.plot([], [], marker="|", ms=9, mew=1.4, color=C["red"], lw=0, label="within-tree null mean")
    ax.axvline(0, color=C["black"], lw=0.7)
    ax.set_yticks(range(len(sigs)))
    ax.set_yticklabels([s[2] for s in sigs[::-1]])
    ax.set_ylim(-0.6, len(sigs) - 0.2)
    ax.set_xlim(-0.1, 0.8)
    ax.set_xlabel(r"$P(\mathrm{child}\,|\,\mathrm{parent}{=}1) - P(\mathrm{child}\,|\,\mathrm{parent}{=}0)$")
    ax.set_title("(a) one hop, by signal")
    ax.legend(loc="upper center", frameon=False, fontsize=6, bbox_to_anchor=(0.45, -0.3), ncol=1)
    ax.grid(axis="y", visible=False)

    # (b) edge smoothness lift 1 - D_obs / D_null on the common edge set, two nulls.
    ax = axes[1]
    rows = [("payment", ce["common_edges_paid"]), ("X/FC level 2+", ce["common_edges_social2"])]
    assert abs(ce["common_edges_paid"]["lift_rewire_analytic"]
               - sm["paid"]["degree_preserving_rewire"]["lift"]) < 1e-3
    nulls = [("lift_rewire_analytic", "degree-preserving rewiring", C["blue"], "o"),
             ("lift_tree_x_week", r"rewiring within tree $\times$ week", C["orange"], "s")]
    for j, (key, lab, col, mk) in enumerate(nulls):
        xs = [i + (j - 0.5) * 0.28 for i in range(len(rows))]
        ax.bar(xs, [r[1][key] for r in rows], width=0.26, color=col, label=lab)
        for x, r in zip(xs, rows):
            ax.text(x, 0.02, f"{r[1][key]:.2f}", ha="center", va="bottom", fontsize=6.5, color="white")
    lo, hi = sm["paid"]["lift_vs_rewire_ci95_cluster_bootstrap_inviters"]
    v = ce["common_edges_paid"]["lift_rewire_analytic"]
    ax.errorbar(-0.14, v, yerr=[[v - lo], [hi - v]], fmt="none", color=C["black"], elinewidth=0.8,
                capsize=2)
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylim(0, 0.9)
    ax.set_ylabel(r"lift $1 - D_{\mathrm{obs}}/D_{\mathrm{null}}$")
    ax.set_title(f"(b) edge smoothness, {ce['common_edges_paid']['edges']:,} common edges")
    ax.legend(loc="upper right", frameon=False, fontsize=6)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "r5_one_hop.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- R6: persistence across generations
def fig_r6_generations() -> None:
    if COA is None:
        print("skip r6_generations: COA_DIR is unset or not a directory")
        return
    g = load(COA / "valko-spectral" / "generations.json")["paid"]
    ks = [1, 2, 3, 4, 5, 6]
    phi = [g[str(k)]["phi"] for k in ks]
    lo = [g[str(k)]["ci95"][0] for k in ks]
    hi = [g[str(k)]["ci95"][1] for k in ks]
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    ax.errorbar(ks, phi, yerr=[[p - l for p, l in zip(phi, lo)], [h - p for p, h in zip(phi, hi)]],
                fmt="o-", ms=4, lw=1, color=C["blue"], elinewidth=0.8, capsize=2,
                label=r"observed $\varphi_k$, 95% ancestor bootstrap")
    ax.plot(ks, [g[str(k)]["markov_phi1^k"] for k in ks], "s--", ms=3.5, lw=1, color=C["grey"],
            label=r"first-order chain $\varphi_1^k$")
    ax.plot(ks, [g[str(k)]["null_tree_x_week_mean"] for k in ks], "^:", ms=3.5, lw=1,
            color=C["red"], label=r"null mean, permutation within tree $\times$ week")
    for k in ks:
        ax.text(k, -0.07, f"{g[str(k)]['pairs']:,}", ha="center", va="top", fontsize=5.5,
                color=C["grey"])
    ax.set_xticks(ks)
    ax.set_xlabel("generations $k$ between descendant and ancestor (pairs below)", labelpad=9)
    ax.set_ylabel(r"$\varphi_k$ (payment)")
    ax.set_ylim(-0.12, 0.8)
    ax.axhline(0, color=C["black"], lw=0.6)
    ax.legend(loc="upper center", frameon=False, fontsize=6, ncol=2, bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    fig.savefig(OUT / "r6_generations.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- R7: attack credit, closed form
def credit_geometric(F: int, h: int, w: float) -> float:
    """One attested root, F-ary sybil tree of depth h, each descendant at generation g gets w^g."""
    return sum((F * w) ** g for g in range(1, h + 1))


def credit_conserved(F: int, h: int, w: float, cut: int | None = None) -> float:
    """Each node passes w times its mass, split over its F children: generation g holds w^g in total.
    With cut = c, credit stops after c consecutive unattested hops (all sybils are unattested)."""
    top = h if cut is None else min(h, cut)
    return sum(w ** g for g in range(1, top + 1))


def fig_r7_attack_credit() -> None:
    if COA is None:
        print("skip r7_attack_credit: COA_DIR is unset or not a directory")
        return
    rr = load(COA / "delegation" / "rules_results.json")
    w = rr["w"]
    ref = rr["attacker_credit_one_proof"]
    for F in (1, 10, 100):  # the tabulated simulation values agree with the closed forms
        for h in (1, 2, 4, 8):
            assert math.isclose(credit_geometric(F, h, w), ref["naive"][f"F{F}_h{h}"], rel_tol=1e-3)
            assert abs(credit_conserved(F, h, w) - ref["conserve"][f"F{F}_h{h}"]) < 1e-3
            assert abs(credit_conserved(F, h, w, 2) - ref["conserve_cut2"][f"F{F}_h{h}"]) < 1e-3
    hs = list(range(1, 9))
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    for F, col in ((2, C["sky"]), (10, C["orange"]), (100, C["red"])):
        ax.plot(hs, [credit_geometric(F, h, w) for h in hs], "o-", ms=3, lw=1, color=col,
                label=f"geometric inheritance, $F = {F}$")
    ax.plot(hs, [credit_conserved(10, h, w) for h in hs], "s-", ms=3, lw=1.2, color=C["blue"],
            label="fanout-normalized delegation, any $F$")
    ax.plot(hs, [credit_conserved(10, h, w, 2) for h in hs], "D--", ms=3, lw=1, color=C["green"],
            label="fanout-normalized, cut after two unattested hops")
    ax.axhline(w / (1 - w), color=C["black"], lw=0.7, ls=":")
    ax.text(4.5, 0.17, r"dotted: bound $w/(1-w)$", ha="center", va="center", fontsize=6.5)
    ax.set_ylim(0.08, 1e15)
    ax.set_yscale("log")
    ax.set_xticks(hs)
    ax.set_xlabel("depth $h$ of the sybil tree below one attested fact")
    ax.set_ylabel(f"total credit (units of root credit), $w = {w:g}$")
    ax.legend(loc="upper left", frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "r7_attack_credit.pdf", bbox_inches="tight")
    plt.close(fig)



# ---------------------------------------------------------------- Simulation (agent-based model)
RULE = {"a": ("geometric inheritance", C["red"], "o"), "b": ("fanout-normalized delegation", C["blue"], "s"),
        "c": ("fanout-normalized, two-hop cut", C["green"], "D")}


def _ci(ax, xs, cis, **kw):
    m = [c["mean"] for c in cis]
    lo = [c["mean"] - c["lo"] for c in cis]
    hi = [c["hi"] - c["mean"] for c in cis]
    ax.errorbar(xs, m, yerr=[lo, hi], capsize=2, ms=3.5, lw=1, elinewidth=0.8, **kw)


def fig_q1_sim() -> None:
    if ABM is None:
        print("skip q1_sim: ABM_DIR is unset or not a directory")
        return
    f = load(ABM / "results_q1_forest.json")
    p = load(ABM / "results_q1_playground.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    ax = axes[0]
    sp = [r for r in f["spawn_demo_w05"] if r["topo"] == "direct" and r["F"] == 10]
    for rule, (lab, col, mk) in RULE.items():
        rr = sorted([r for r in sp if r["rule"] == rule], key=lambda r: r["h"])
        ax.plot([max(r["n_sub"], 0.5) for r in rr], [r["mint_ratio"]["mean"] for r in rr], marker=mk,
                ms=3.5, lw=1, color=col, label=lab)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_yscale("log")
    ax.set_xlabel("sub-agents created ($F = 10$, depth 0 to 4)")
    ax.set_ylabel("score multiplier of the target")
    ax.set_title("(a) spawning, seeded by real data")
    ax.legend(frameon=False, fontsize=6)
    ax = axes[1]
    rows = [r for r in f["main_c_low10_c_soc10"] if r["w"] == 0.5 and r["m"] == 10]
    for i, (rule, (lab, col, mk)) in enumerate(RULE.items()):
        rr = sorted([r for r in rows if r["rule"] == rule], key=lambda r: r["g"])
        _ci(ax, [j + (i - 1) * 0.1 for j in range(len(rr))], [r["spend_top1"] for r in rr], color=col,
            fmt=mk, label=lab)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["0", "10", "100"])
    ax.set_xlabel("attack edges $g$ (10 sybils)")
    ax.set_ylabel("spend to top 1% (price units)")
    ax.set_title("(b) cost to top 1%, seeded by real data")
    ax = axes[2]
    for mode, cb, lab, col, mk in (("spend", 0, "single spend signal", C["black"], "o"),
                                   ("joint_free", 10, "joint score, 10 USD/level", C["orange"], "s"),
                                   ("joint_free", 100, "joint score, 100 USD/level", C["purple"], "^")):
        rr = sorted([r for r in p["cost"] if r["mode"] == mode and r["c_band"] == cb and r["rule"] == "b"
                     and r["g"] == 10 and r["target"] == "top1" and r["m"] > 0], key=lambda r: r["m"])
        _ci(ax, [r["m"] for r in rr], [r["cost"] for r in rr], color=col, fmt=mk, label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"sybils $n_{\mathrm{s}}$ ($g = 10$)")
    ax.set_ylabel("cost to top 1% (USD)")
    ax.set_title("(c) synthetic graph, fanout-normalized")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "q1_sim.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_q3_sim() -> None:
    if ABM is None:
        print("skip q3_sim: ABM_DIR is unset or not a directory")
        return
    d = load(ABM / "results_q3.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharey=True)
    for ax, kind, title in ((axes[0], "forest", "(a) seeded by real data"),
                            (axes[1], "playground", "(b) synthetic graph")):
        for r in d[kind]["configs"]:
            y = r["rank_traj_median_over_seeds"]
            gate = "exploration gated on payment" if r["fresh_gate"] else "uniform exploration"
            lab = gate + (", whitewashers" if r["whitewash"] else "")
            ax.plot(range(1, len(y) + 1), y, ls="--" if r["whitewash"] else "-",
                    color=C["blue"] if r["fresh_gate"] else C["grey"], lw=1, label=lab)
        ax.axhline(20, color=C["black"], lw=0.6, ls=":")
        ax.text(2, 24, "shortlist (top 20)", fontsize=6, va="top")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_xlabel("rounds since entry")
        ax.set_title(title)
    axes[0].set_ylabel("median newcomer rank")
    axes[0].set_ylim(5000, 10)
    axes[0].legend(frameon=False, fontsize=6, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "q3_sim.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_q4_sim() -> None:
    if ABM is None:
        print("skip q4_sim: ABM_DIR is unset or not a directory")
        return
    d = load(ABM / "results_q4.json")
    taus = d["tau_grid"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, kind, title in ((axes[0], "forest", "(a) seeded by real data"),
                            (axes[1], "playground", "(b) synthetic graph")):
        q = d[kind]
        for x, col in ((10, C["blue"]), (100, C["red"])):
            be = sorted([b for b in q["break_even"] if b["x"] == x], key=lambda b: b["tau"])
            ps = [b["p_star_sim"] if b["p_star_sim"] is not None else 2.0 for b in be]
            pc = [b["p_star_closed_form"] if b["p_star_closed_form"] is not None else 2.0 for b in be]
            ax.plot(range(len(taus)), ps, marker="o", ms=3.5, lw=1, color=col, label=f"$x = {x}$, simulation")
            ax.plot(range(len(taus)), pc, ls="--", lw=1, color=col, label=f"$x = {x}$, closed form")
        ax.set_yscale("log")
        ax.set_xticks(range(len(taus)))
        ax.set_xticklabels([str(t) for t in taus])
        ax.set_xlabel(r"revocation delay $\tau$ (rounds)")
        ax.set_title(f"{title}: $C = {q['C']['mean']:.0f}$, "
                     rf"$\beta = {q['lambda_per_round']['mean']:.1f}$")
    axes[0].set_yticks([0.01, 0.1, 1.0, 2.0])
    axes[0].set_yticklabels(["0.01", "0.1", "1", "none"])
    axes[0].set_ylabel(r"break-even detection $p^*$")
    axes[0].legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "q4_sim.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fig_r1()
    fig_r7_attack_credit()
    fig_q1_sim()
    fig_q4_sim()
    for p in sorted(OUT.glob("*.pdf")):
        print("wrote", p.relative_to(REPO))


if __name__ == "__main__":
    main()
