"""Aggregate out/raw_q3_regret.json into out/results_q3_regret.json and draw figures/fig3b_q3_regret.pdf
(added 2026-11-04). Mean and 95% percentile-bootstrap interval over seeds (2000 resamples, fixed rng), per round
for the curves. The figure reads only the results file."""
import numpy as np, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, dump, ROOT
from analyze import ci

LF = "simulation seeded by real data"; LS = "SYNTHETIC"
NAME = {"standing": "standing only", "eps05_none": "eps 0.05 ungated", "eps05_paid": "eps 0.05 paid-gated",
        "thompson": "Thompson", "ucb": "UCB", "reserve05": "reserved 5%", "reserve10": "reserved 10%",
        "oracle": "oracle"}
COL = {"standing": "#222222", "eps05_none": "#7f7f7f", "eps05_paid": "#b0b0b0", "thompson": "#c0392b",
       "ucb": "#e67e22", "reserve05": "#2c6fbb", "reserve10": "#27a35a", "oracle": "#8e44ad"}


def band(M, nb=2000):
    """M: seeds x rounds. Per-round mean and percentile-bootstrap 95% band over seeds."""
    rng = np.random.default_rng(0)
    idx = rng.integers(0, M.shape[0], size=(nb, M.shape[0]))
    bs = M[idx].mean(1)
    return M.mean(0), np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def main():
    raw = load("raw_q3_regret.json")
    H = raw["horizon"]; runs = raw["runs"]
    out = {"settings": "Q3 exposure setting (q3_exposure.py: 10 newcomers at round 10, Q = 0.95, skill 1, single claim, "
           "mass 1.2; rule b w = 0.5; same intents and worlds), rerun because raw_q3_exposure.json holds no per-round "
           f"chosen-provider qualities. Seeds {raw['seeds'][0]}..{raw['seeds'][-1]} ({len(raw['seeds'])}), horizon {H} "
           "rounds after newcomer entry. Expected outcome of a selection = Q_j * skill_jk * fit(a_i, a_j) (true success "
           "probability; fit = 1 in the forest). Regret per selection = best expected outcome among the round's eligible "
           "providers for that request (requester excluded) minus the chosen provider's. Cumulative regret = sum over all "
           "selections in all intents, in expected successes. Oracle policy = always choose that best provider (no "
           "capacity limit in the model). Newcomer regret: on requests in the newcomers' intent whose best option is a "
           "newcomer, best newcomer's expected outcome minus the chosen provider's. Newcomer gap (secondary): "
           "max(0, best newcomer - chosen) on every request in the newcomers' intent.",
           "horizon": H, "seeds": raw["seeds"], "whitewash_conditions": raw["whitewash"], "policies": raw["policies"],
           "wall_seconds": raw["seconds"], "nproc": raw["nproc"],
           "cpu_seconds_sum": float(sum(r["seconds"] for r in runs))}
    for kind in ("forest", "playground"):
        rows = []
        for ww in raw["whitewash"]:
            orc = {r["seed"]: r for r in runs if r["kind"] == kind and r["whitewash"] == ww and r["policy"] == "oracle"}
            for pol in raw["policies"]:
                g = sorted([r for r in runs if r["kind"] == kind and r["whitewash"] == ww and r["policy"] == pol],
                           key=lambda r: r["seed"])
                if not g:
                    continue
                reg = np.array([r["regret"] for r in g]); cum = reg.cumsum(1)
                nsel = np.array([r["n_sel"] for r in g]).sum(1)
                psum = np.array([r["p_sum"] for r in g]).sum(1); bsum = np.array([r["best_sum"] for r in g]).sum(1)
                m, lo, hi = band(cum)
                cross = [np.sum(orc[r["seed"]]["p_sum"]) / np.sum(orc[r["seed"]]["n_sel"]) - np.sum(r["p_sum"]) / np.sum(r["n_sel"])
                         for r in g if r["seed"] in orc]
                ev = np.array([np.sum(r["nc_events"]) for r in g])
                rows.append(dict(
                    whitewash=bool(ww), policy=pol, n_seeds=len(g),
                    cum_regret_final=ci(cum[:, -1]),
                    cum_regret_at={str(h): ci(cum[:, h - 1]) for h in (10, 40, 100, H) if h <= H},
                    regret_per_selection=ci(reg.sum(1) / nsel),
                    chosen_expected_outcome=ci(psum / nsel), oracle_expected_outcome_inrun=ci(bsum / nsel),
                    cross_run_gap_vs_oracle_run_per_selection=ci(cross) if cross else None,
                    selections_per_round=ci(nsel / H),
                    newcomer_best_events=ci(ev),
                    newcomer_regret_cum=ci([np.sum(r["nc_regret"]) for r in g]),
                    newcomer_gap_cum=ci([np.sum(r["nc_gap"]) for r in g]),
                    newcomer_gap_per_intent_request=ci([np.sum(r["nc_gap"]) / max(np.sum(r["n_k"]), 1) for r in g]),
                    incumbents_with_quality_ge_newcomer_at_entry=ci([r["n_incumbents_ge_newcomer_entry"] for r in g]),
                    eligible_incumbents_at_entry=ci([r["n_elig_incumbents_entry"] for r in g]),
                    curve=dict(mean=m.tolist(), lo=lo.tolist(), hi=hi.tolist())))
        out[kind] = dict(label=LF if kind == "forest" else LS, configs=rows)
    dump("results_q3_regret.json", out)
    print("ok results_q3_regret")
    fig()


def fig():
    q = load("results_q3_regret.json")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig_, axs = plt.subplots(1, 2, figsize=(10, 3.4)); fig_.subplots_adjust(wspace=0.28)
    for ax, kind, ttl in ((axs[0], "forest", "A. Forest (simulation seeded by real data)"),
                          (axs[1], "playground", "B. Playground (SYNTHETIC)")):
        for pol in q["policies"]:
            r = next((x for x in q[kind]["configs"] if x["policy"] == pol and not x["whitewash"]), None)
            if r is None:
                continue
            c = r["curve"]; x = np.arange(1, len(c["mean"]) + 1)
            m, lo, hi = (np.array(c[k]) / 1e3 for k in ("mean", "lo", "hi"))
            ax.plot(x, m, color=COL[pol], lw=1.2, ls="--" if pol == "oracle" else "-", label=NAME[pol])
            ax.fill_between(x, lo, hi, color=COL[pol], alpha=0.18, lw=0)
        ax.set_xlabel("round after newcomer entry")
        ax.set_ylabel("cumulative regret (thousand expected successes)")
        ax.set_title(ttl); ax.set_xlim(0, q["horizon"]); ax.set_ylim(bottom=0)
    axs[1].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig_.savefig(os.path.join(ROOT, "figures", "fig3b_q3_regret.pdf"), bbox_inches="tight",
                 metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig_)
    print("ok fig3b_q3_regret.pdf")


if __name__ == "__main__":
    main()
