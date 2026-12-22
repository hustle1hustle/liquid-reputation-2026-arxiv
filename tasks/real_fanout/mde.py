"""Minimum detectable AUC lift of the attested profile, per outcome and cut-off. Aggregates only.

The test is the paired lift d_j = AUC(+att) - AUC(reference) over J resampled 50/50 splits, with the
Nadeau and Bengio (2003) corrected variance of its mean:

    se_c^2 = (1/J + n_test/n_train) * s^2,        s^2 = sample variance of d_j over the splits.

Minimum detectable effect at two-sided alpha = 0.05 and power 0.8, t with J - 1 degrees of freedom:

    MDE = (t_{0.975, J-1} + t_{0.80, J-1}) * se_c                     (normal-shift approximation)

and, as a check, the exact value: the delta at which a noncentral t with J - 1 df and noncentrality
delta / se_c exceeds t_{0.975, J-1} in absolute value with probability 0.8. The paper's registered
Q2 rule (interval lower bound above 0.01) needs MDE_Q2 = 0.01 + (t_{0.975} + t_{0.80}) * se_c.
s is read from the per-split lifts when the results file stores them, else recovered from the
stored 95% interval half-width h as s = h / (t_{0.975, J-1} * sqrt(1/J + n_test/n_train)).
s^2 is treated as known; with J = 10 it is itself noisy, so these are planning numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

HERE = Path(__file__).resolve().parent
FILES = {"invites": "results.json", "new_award": "results_new_award.json",
         "new_onchain_trading_award": "results_new_award_onchain_trading.json"}
REFS = {"att_over_engagement": "lift_att_over_engagement",
        "att_over_best_without_att": "lift_att_over_best_without_att"}
ALPHA, POWER = 0.05, 0.8


def exact_mde(se, df):
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    pw = lambda d: stats.nct.sf(tc, df, d / se) + stats.nct.cdf(-tc, df, d / se)
    return optimize.brentq(lambda d: pw(d) - POWER, 1e-9, 8 * se)


def mde_row(s, J, nte, ntr, observed, source):
    df = J - 1
    se = math.sqrt((1 / J + nte / ntr) * s ** 2)
    k = stats.t.ppf(1 - ALPHA / 2, df) + stats.t.ppf(POWER, df)
    return {"observed_lift": round(observed, 4), "sd_over_splits": round(s, 5), "se_corrected": round(se, 5),
            "mde": round(k * se, 4), "mde_exact_nct": round(exact_mde(se, df), 4),
            "mde_q2_rule": round(0.01 + k * se, 4), "sd_source": source}


def main():
    out = {"label": "REAL-DERIVED (REP Web, pseudonymized). Aggregate metrics only.",
           "formula": "MDE = (t_{0.975,J-1} + t_{0.80,J-1}) * sqrt((1/J + n_test/n_train) * s^2); "
                      "s^2 = split-to-split variance of the paired AUC lift (Nadeau-Bengio corrected)",
           "alpha": ALPHA, "power": POWER, "outcomes": {}}
    for outcome, fn in FILES.items():
        p = HERE / fn
        if not p.exists():
            continue
        res = json.loads(p.read_text())
        out["outcomes"][outcome] = {}
        for T, r in res["cutoffs"].items():
            st = r["setup"]
            N, J = st["evaluated_users"], st["seeds"]
            nte, ntr = st.get("n_test", N - N // 2), st.get("n_train", N // 2)
            row = {"evaluated_users": N, "positives": st["positives"], "splits": J}
            for ref, key in REFS.items():
                for m, d in r[key].items():
                    raw = r.get("lift_auc_per_split", {}).get(ref, {}).get(m)
                    if raw is not None:
                        s, obs, src = float(np.std(raw, ddof=1)), float(np.mean(raw)), "per-split lifts"
                    else:
                        h = (d["auc"]["hi"] - d["auc"]["lo"]) / 2
                        s = h / (stats.t.ppf(0.975, J - 1) * math.sqrt(1 / J + nte / ntr))
                        obs, src = d["auc"]["mean"], "recovered from the 95% interval"
                    row[f"{ref}|{m}"] = mde_row(s, J, nte, ntr, obs, src)
            out["outcomes"][outcome][T] = row
    (HERE / "mde.json").write_text(json.dumps(out, indent=2) + "\n")
    for o, d in out["outcomes"].items():
        for T, row in d.items():
            for k, v in row.items():
                if isinstance(v, dict):
                    print(f"{o:26s} {T} {k:36s} obs {v['observed_lift']:+.4f}  MDE {v['mde']:.4f} "
                          f"(nct {v['mde_exact_nct']:.4f}, Q2 rule {v['mde_q2_rule']:.4f})  [{v['sd_source']}]")


if __name__ == "__main__":
    main()
