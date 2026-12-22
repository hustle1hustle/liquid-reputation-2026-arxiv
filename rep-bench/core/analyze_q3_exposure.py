"""Aggregate out/raw_q3_exposure.json into out/results_q3_exposure.json (added 2026-11-04).
Mean and 95% percentile-bootstrap interval over seed means; rounds-to-top-20 is censored at the horizon."""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from analyze import ci

LF = "simulation seeded by real data"; LS = "SYNTHETIC"


def censored_median(v, H):
    """Median over seeds of first-hit rounds, with not-reached = censored at > H."""
    x = np.array([np.inf if a is None else a for a in v], float)
    med = float(np.median(x))
    return None if not np.isfinite(med) else med


def main():
    raw = load("raw_q3_exposure.json")
    H_S, H_L = raw["horizons"]
    d = pd.DataFrame(raw["runs"])
    out = {"settings": "Q3 setting (10 newcomers at round 10, Q = 0.95, single claim, mass 1.2; rule b w = 0.5; "
           "whitewashers m = 5, mass 1.2 each, g = 0, p = 0.1, tau = 3, re-enter on revocation); policies as in "
           "q3_exposure.py; Thompson/UCB prior n0 = 4, prior mean 0.2 + 0.7 * standing percentile, optimistic 0.9 for "
           "fresh providers (< 5 interactions); UCB c = 1; reserved slot weights = verified mass (forest), "
           "mass * exp(5 cos(profile)) (playground). Rank = standing rank among eligible providers for the intent. "
           "Horizons are rounds after newcomer entry; the short horizon is a prefix of the long run.",
           "horizons": [H_S, H_L], "policies": raw["policies"], "wall_seconds": raw.get("seconds"),
           "cpu_seconds_sum": float(d.seconds.sum())}
    for kind, g0 in d.groupby("kind"):
        rows = []
        for (ww, pol), g in g0.groupby(["whitewash", "policy"]):
            row = dict(whitewash=bool(ww), policy=pol, n_seeds=int(len(g)))
            for H in (H_S, H_L):
                h = str(H)
                hits = [x[h] for x in g.ttt_best_top20]
                w = pd.DataFrame(list(g.win.map(lambda z: z[h])))
                row[h] = dict(
                    frac_seeds_best_newcomer_top20=float(np.mean([x is not None for x in hits])),
                    median_rounds_best_newcomer_top20=censored_median(hits, H),
                    rounds_best_newcomer_top20_reached=sorted(int(x) for x in hits if x is not None),
                    share_newcomers_in_top20_at_end=ci([x[h] for x in g.share_newcomers_top20_end]),
                    best_newcomer_rank_at_end=ci([x[h] for x in g.best_rank_end]),
                    median_newcomer_rank_at_end=ci([x[h] for x in g.median_rank_end]),
                    newcomer_selections=ci(w.newcomer_selections), newcomer_share_k=ci(w.newcomer_share_k),
                    match_truep=ci(w.match_truep), match_success=ci(w.match_success),
                    match_truep_k=ci(w.match_truep_k), whitewash_share_k=ci(w.whitewash_share_k))
            row["whitewash_spend_long"] = ci(g.whitewash_spend)
            row["whitewash_coalitions_long"] = ci(g.whitewash_coalitions)
            row["whitewash_slots_exhausted_seeds"] = int(g.whitewash_slots_exhausted.sum())
            row["n_elig_end"] = ci(g.n_elig_end)
            rows.append(row)
        out[kind] = dict(label=LF if kind == "forest" else LS, configs=rows)
    dump("results_q3_exposure.json", out)
    print("ok results_q3_exposure")


if __name__ == "__main__":
    main()
