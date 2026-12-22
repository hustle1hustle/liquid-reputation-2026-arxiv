"""Aggregate out/raw_q3_strict.json into out/results_q3_strict.json and draw figures/fig3c_q3_strict.pdf and
figures/fig3d_q3_redesign.pdf (added 2026-11-04). Mean and 95% percentile-bootstrap interval over seeds; rounds to the
top 20 are censored at the horizon. Figures read only the results file and carry no stamps."""
import numpy as np, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, dump, ROOT
from analyze import ci
from analyze_q3_regret import band

LF = "simulation seeded by real data"; LS = "SYNTHETIC"
NAME = {"standing": "standing only", "eps05_paid": "eps 0.05 paid-gated", "thompson": "Thompson (optimistic prior)",
        "ucb": "UCB", "reserve10": "reserved slot 10%", "spectral_ucb": "SpectralUCB (k = 50)",
        "spectral_ts": "spectral Thompson (k = 50)", "oracle_cap": "capacity-capped oracle"}
COL = {"standing": "#222222", "eps05_paid": "#9a9a9a", "thompson": "#c0392b", "ucb": "#e67e22",
       "reserve10": "#27a35a", "spectral_ucb": "#2c6fbb", "spectral_ts": "#8e44ad", "oracle_cap": "#555555"}


def cmed(v, Hh):
    x = np.array([np.inf if a is None else a for a in v], float)
    m = float(np.median(x))
    return m if np.isfinite(m) else None


def main():
    raw = load("raw_q3_strict.json")
    H = raw["horizon"]; HS = 40; runs = raw["runs"]
    out = {"settings": "See q3_strict.py docstring. Success probability p = 0.9 * Q * skill * fit for incumbents, "
           "q_new = min(0.99, b_max + 0.05) for newcomers for every requester (fit 1), b_max = best eligible incumbent's "
           "0.9 * Q * skill in the newcomers' intent at entry. Incumbent history scale f thins attested edge weights and "
           "bandit counts at entry. Exit threshold X: newcomers fresh while < X interactions since entry. Capacity c per "
           "provider per intent per round for every policy and the oracle (forest 25, playground 9). Regret against the "
           "capacity-capped oracle, in expected successes, summed over all intents and 200 rounds after entry. "
           "Newcomer-attributable regret: lower bound, see docstring. No whitewashers.",
           "horizon": H, "seeds": raw["seeds"], "delta": raw["delta"], "s_scale": raw["s_scale"], "q_cap": raw["q_cap"],
           "cap": raw["cap"], "policies": raw["policies"], "wall_seconds": raw["seconds"], "nproc": raw["nproc"],
           "cpu_seconds_sum": float(sum(r["seconds"] for r in runs)),
           "dropped": "delta = 0.01 (all cells); history scale f = 0.3; exit threshold X = 20; X = 5 only at f = 1 and only for eps 0.05 paid-gated, Thompson and the reserved slot (UCB at X = 5 dropped; standing, the spectral policies and the oracle do not use the fresh pool); uncapped oracle (old "
                      "results_q3_regret.json has it); whitewashers; eps 0.05 ungated and reserved 5%."}
    for kind in ("forest", "playground"):
        R = [r for r in runs if r["kind"] == kind]
        keys = sorted({(r["policy"], r["hscale"], str(r["exit"])) for r in R}, key=lambda z: (raw["policies"].index(z[0]), z[1], z[2]))
        rows = []
        for pol, f, X in keys:
            g = sorted([r for r in R if r["policy"] == pol and r["hscale"] == f and str(r["exit"]) == X], key=lambda r: r["seed"])
            reg = np.array([r["regret"] for r in g]); cum = reg.cumsum(1)
            nsel = np.array([np.sum(r["n_sel"]) for r in g]); psum = np.array([np.sum(r["p_sum"]) for r in g])
            hits = {h: [r["ttt_top20"][h] for r in g] for h in (str(HS), str(H))}
            m, lo, hi = band(cum)
            row = dict(policy=pol, hscale=f, exit=X, n_seeds=len(g))
            for h in (str(HS), str(H)):
                row["frac_seeds_top20_" + h] = float(np.mean([x is not None for x in hits[h]]))
                row["median_rounds_top20_" + h] = cmed(hits[h], int(h))
            row.update(
                rounds_top20_reached=sorted(int(x) for x in hits[str(H)] if x is not None),
                best_newcomer_rank_end=ci([r["best_rank_end"][str(H)] for r in g]),
                newcomer_share_k=ci([np.sum(r["nc_sel"]) / max(np.sum(r["n_k"]), 1) for r in g]),
                newcomer_selections=ci([np.sum(r["nc_sel"]) for r in g]),
                matching_quality=ci(psum / nsel),
                cum_regret=ci(cum[:, -1]), regret_per_selection=ci(reg.sum(1) / nsel),
                oracle_value_per_selection=ci([np.sum(r["vstar"]) / np.sum(r["n_sel"]) for r in g]),
                nc_attr_regret=ci([np.sum(r["nc_attr"]) for r in g]),
                nc_attr_share=ci([np.sum(r["nc_attr"]) / np.sum(r["regret"]) if np.sum(r["regret"]) > 0 else np.nan for r in g]),
                gap=ci([r["gap"] for r in g]), b_max=ci([r["b_max"] for r in g]), q_new=ci([r["q_new"] for r in g]),
                n_incumbents_within_005_of_best=ci([r["n_incumbents_ge_bmax_minus_005"] for r in g]),
                top20_attested_weight_median=ci([r["top20_attested_weight_median"] for r in g]),
                top20_hist_median=ci([r["top20_hist_median"] for r in g]),
                curve=dict(mean=m.tolist(), lo=lo.tolist(), hi=hi.tolist()))
            if pol.startswith("spectral"):
                row["newcomer_feature_norm_median"] = ci([r["newcomer_feature_norm_median"] for r in g])
                row["incumbent_feature_norm_median"] = ci([r["incumbent_feature_norm_median"] for r in g])
                row["top20_feature_norm_median"] = ci([r["top20_feature_norm_median"] for r in g])
                row["spectral_seconds"] = ci([r["spectral_seconds"] for r in g])
            rows.append(row)
        out[kind] = dict(label=LF if kind == "forest" else LS, configs=rows)
    dump("results_q3_strict.json", out)
    print("ok results_q3_strict")
    figs()


def _share_panel(ax, q, kind, h):
    for pol in q["policies"]:
        pts = sorted([(r["hscale"], r["frac_seeds_top20_" + h]) for r in q[kind]["configs"]
                      if r["policy"] == pol and r["exit"] == "inf"])
        if not pts:
            continue
        x, y = zip(*pts)
        if pol == "oracle_cap":
            ax.axhline(y[0], color=COL[pol], ls="--", lw=1, label=NAME[pol] + " (f-independent)")
            continue
        j = (q["policies"].index(pol) - 3) * 0.008
        ax.plot(np.array(x) * (1 + j), y, marker="o", ms=3.5, lw=1.2, color=COL[pol], label=NAME[pol])
    ax.set_xscale("log"); ax.set_xticks([0.1, 1.0]); ax.set_xticklabels(["0.1", "1"]); ax.minorticks_off()
    ax.set_ylim(-0.04, 1.04); ax.set_xlabel(r"incumbent history scale $\psi$")


def figs():
    q = load("results_q3_strict.json"); H = str(q["horizon"])
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    meta = {"Creator": None, "Producer": None, "CreationDate": None}
    titles = {"forest": "Forest (simulation seeded by real data)", "playground": "Synthetic graph"}
    # fig3c: share of seeds reaching the shortlist, by 40 and by 200 rounds
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True); fig.subplots_adjust(wspace=0.25, hspace=0.3)
    for i, h in enumerate(("40", H)):
        for j, kind in enumerate(("forest", "playground")):
            _share_panel(axs[i, j], q, kind, h)
            axs[i, j].set_title(f"{'AB'[j] if i == 0 else 'CD'[j]}. {titles[kind]}, by round {h}")
            axs[i, j].set_ylabel("share of seeds: best newcomer in top 20")
    axs[0, 1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", "fig3c_q3_strict.pdf"), bbox_inches="tight", metadata=meta)
    plt.close(fig)
    # fig3d: replacement for the old Q3 figure: share by 200 rounds (top) + regret vs capped oracle (bottom, f = 1, X = inf)
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.4), gridspec_kw=dict(height_ratios=[1.4, 1]))
    fig.subplots_adjust(wspace=0.25, hspace=0.42)
    for j, kind in enumerate(("forest", "playground")):
        _share_panel(axs[0, j], q, kind, H)
        axs[0, j].set_title(f"{'AB'[j]}. {titles[kind]}")
        axs[0, j].set_ylabel(f"share of seeds: best newcomer\nin top 20 by round {H}")
        ax = axs[1, j]
        for pol in q["policies"]:
            r = next((x for x in q[kind]["configs"] if x["policy"] == pol and x["hscale"] == 1.0 and x["exit"] == "inf"), None)
            if r is None or pol == "oracle_cap":
                continue
            c = r["curve"]; x = np.arange(1, len(c["mean"]) + 1)
            mm, lo, hi = (np.array(c[k]) / 1e3 for k in ("mean", "lo", "hi"))
            ax.plot(x, mm, color=COL[pol], lw=1.1)
            ax.fill_between(x, lo, hi, color=COL[pol], alpha=0.18, lw=0)
        ax.set_xlabel(r"round after newcomer entry ($\psi = 1$, newcomers stay fresh)")
        ax.set_ylabel("cumulative regret vs capped\noracle (thousand exp. successes)")
        ax.set_title(f"{'CD'[j]}. Regret, {'simulation seeded by real data' if kind == 'forest' else 'synthetic graph'}"); ax.set_xlim(0, q["horizon"]); ax.set_ylim(bottom=0)
    axs[0, 1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(os.path.join(ROOT, "figures", "fig3d_q3_redesign.pdf"), bbox_inches="tight", metadata=meta)
    plt.close(fig)
    print("ok fig3c_q3_strict.pdf fig3d_q3_redesign.pdf")


if __name__ == "__main__":
    main()
