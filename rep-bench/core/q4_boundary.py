"""Q4 near the boundary (added 2026-11-04). Reads out/raw_dyn_q4.json only (no new simulation).

1. Recomputes the per-seed realised extraction exactly as analyze.q4 does (same RNG, same order), and checks
   it against out/results_q4.json.
2. Sign agreement (mean profit over seeds > 0) between simulation and closed forms, split into cells near the
   break-even boundary (simulated revenue / cost within a factor 2: 0.5 <= x * E[count] / C <= 2) and far.
   The split is also reported with the ratio taken from the original closed form.
3. Closed forms for the expected extraction count E[n] (profit = x E[n] - C):
     original        1/p + lambda tau
     half_round      1/p + lambda (tau + 1/2)
     batched         lambda (1/q + tau),  q = 1 - (1 - p)^lambda   (revocation acts at round granularity: the
                     whole detection round is extracted, and the detection round is Geometric(q) in rounds)
     batched_capped  E[min(lambda (G + tau), lambda H)], G ~ Geometric(q), H = 40 (the simulated horizon)
     batched_capped_front  as batched_capped with lambda = mean selections over the first 10 rounds
                     (diagnostic: the selection rate decays after acquisition)
   lambda = per-seed mean selections per round over the 40-round horizon (as in the paper) unless stated.
4. Cells where the simulated count exceeds the original closed-form count, and the reverse.
"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from analyze import realised, P_GRID, TAU_GRID, X_GRID, ci

H = 40


def cf_counts(p, tau, lam_, lam_front):
    q = 1 - (1 - p) ** lam_
    qf = 1 - (1 - p) ** lam_front
    def capped(lm, qq):
        # E[min(lm (G + tau), lm H)], G ~ Geometric(qq) on {1, 2, ...}
        g = np.arange(1, H + 1)[:, None]
        pg = qq[None, :] * (1 - qq[None, :]) ** (g - 1)
        val = lm[None, :] * np.minimum(g + tau, H)
        tail = (1 - qq) ** H                   # G > H: capped at lm H
        return (pg * val).sum(0) + tail * lm * H
    return {"original": 1 / p + lam_ * tau,
            "half_round": 1 / p + lam_ * (tau + 0.5),
            "batched": lam_ * (1 / q + tau),
            "batched_capped": capped(lam_, q),
            "batched_capped_front": capped(lam_front, qf)}


FORMS = ["original", "half_round", "batched", "batched_capped", "batched_capped_front"]


def main():
    d = pd.DataFrame(load("raw_dyn_q4.json")["runs"])
    ref = load("results_q4.json")
    rng = np.random.default_rng(0)                 # same stream and order as analyze.q4
    out = {"settings": "reads raw_dyn_q4.json; per-seed extraction recomputed as in analyze.q4 (4,000 detection "
           "draws, same RNG); near = 0.5 <= x*E[sim count]/C <= 2; sign = sign of the seed-mean profit",
           "closed_forms": {"original": "x (1/p + lambda tau) = C",
                            "half_round": "x (1/p + lambda (tau + 1/2)) = C",
                            "batched": "x lambda (1/q + tau) = C, q = 1 - (1-p)^lambda",
                            "batched_capped": "x E[min(lambda (G + tau), 40 lambda)] = C, G ~ Geometric(q)",
                            "batched_capped_front": "batched_capped with lambda = mean of first 10 rounds (diagnostic)"}}
    for kind, g in d.groupby("kind"):
        lam_ = np.array([np.mean(x) for x in g.n_sel]); lamf = np.array([np.mean(x[:10]) for x in g.n_sel])
        C = g.C.values; Cm = float(C.mean())
        refcells = {(c["p"], c["tau"], c["x"]): c for c in ref[kind]["cells"]}
        cells, max_dev = [], 0.0
        for p in P_GRID:
            for tau in TAU_GRID:
                ext = np.array([realised(ns, p, tau, rng) for ns in g.n_sel])
                cfc = cf_counts(p, tau, lam_, lamf)
                for x in X_GRID:
                    max_dev = max(max_dev, abs(ext.mean() - refcells[(p, tau, x)]["extraction_count"]["mean"]))
                    sim_prof = float((x * ext - C).mean())
                    row = dict(p=p, tau=tau, x=x, sim_count=float(ext.mean()), sim_profit=sim_prof,
                               ratio_sim=float(x * ext.mean() / Cm),
                               ratio_cf_original=float(x * cfc["original"].mean() / Cm))
                    for f in FORMS:
                        cp = float((x * cfc[f] - C).mean())
                        row[f + "_count"] = float(cfc[f].mean()); row[f + "_profit"] = cp
                        row[f + "_agree"] = bool((sim_prof > 0) == (cp > 0))
                    cells.append(row)
        def agree(sel):
            n = len(sel)
            return {"n_cells": n, **{f: {"agree": int(sum(c[f + "_agree"] for c in sel)),
                                         "share": (sum(c[f + "_agree"] for c in sel) / n) if n else None}
                                     for f in FORMS}}
        near = [c for c in cells if 0.5 <= c["ratio_sim"] <= 2]
        far = [c for c in cells if not 0.5 <= c["ratio_sim"] <= 2]
        near_cf = [c for c in cells if 0.5 <= c["ratio_cf_original"] <= 2]
        far_cf = [c for c in cells if not 0.5 <= c["ratio_cf_original"] <= 2]
        exceed = [dict(p=c["p"], tau=c["tau"], x=c["x"], sim_count=c["sim_count"], cf_count=c["original_count"],
                       ratio=c["sim_count"] / c["original_count"])
                  for c in cells if c["x"] == X_GRID[0] and c["sim_count"] > c["original_count"]]
        below = [dict(p=c["p"], tau=c["tau"], x=c["x"], sim_count=c["sim_count"], cf_count=c["original_count"],
                      ratio=c["sim_count"] / c["original_count"])
                 for c in cells if c["x"] == X_GRID[0] and c["sim_count"] < c["original_count"]]
        n0 = np.mean([x[0] for x in g.n_sel])
        out[kind] = dict(label="simulation seeded by real data" if kind == "forest" else "SYNTHETIC",
                         check_max_abs_dev_vs_results_q4=max_dev, C_mean=Cm, lambda_mean=float(lam_.mean()),
                         lambda_first10=float(lamf.mean()), selections_round0=float(n0),
                         agreement_all=agree(cells), agreement_near=agree(near), agreement_far=agree(far),
                         agreement_near_by_cf_ratio=agree(near_cf), agreement_far_by_cf_ratio=agree(far_cf),
                         count_sim_exceeds_original_pt=exceed, count_sim_below_original_pt=below,
                         note_pt_cells="exceed/below lists are per (p, tau): the count does not depend on x",
                         cells=cells)
    dump("results_q4_boundary.json", out)
    print("q4_boundary ok", {k: out[k]["check_max_abs_dev_vs_results_q4"] for k in ("forest", "playground") if k in out})


if __name__ == "__main__":
    main()
