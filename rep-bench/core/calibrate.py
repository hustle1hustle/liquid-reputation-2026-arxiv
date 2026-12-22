"""Calibration of quality-signal correlation lambda to the measured one-hop payment RR.
Simulation seeded by real data."""
import numpy as np
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

F = load_forest()
fees = F["attrs"].fees.values
obs = fees != "suppressed"
paid = np.isin(fees, ["lt_100", "gte_100"])
both = obs[F["child"]] & obs[F["parent"]]
rr_real, n1, n0 = one_hop_rr(paid, F["child"], F["parent"], both)
paid_rate = paid[obs].mean()
rng = np.random.default_rng(11)
res = {"label": "simulation seeded by real data",
       "real_rr_recomputed": rr_real, "real_pairs_parent_paid": n1, "real_pairs_parent_unpaid": n0,
       "rr_target": RR_TARGET, "paid_rate_observed": paid_rate, "tolerance": 0.3,
       "h_branch": H_BRANCH, "rho_markov": RHO_M, "phi_measured": {"1": 0.595, "6": 0.377}}
# main: RR 6.9. sensitivity: RR 1.7 = 1 + 0.12 * 5.9 (only the ~12% of excess association not
# explained by invite-week timing, coa SYNTHESIS 2.4; rough mapping, stated as such)
for name, tgt in [("main", RR_TARGET), ("timing_adjusted", 1.0 + 0.12 * (RR_TARGET - 1.0))]:
    lam, (m, s), trace, ok = calibrate_lambda(F, paid_rate, rng, target=tgt, reps=30)
    t = norm.ppf(1 - paid_rate)
    ph1, ph6 = [], []
    for _ in range(12):
        _, Z = sim_latent(F, lam, rng)
        ph1.append(phi_k(Z > t, F, 1)); ph6.append(phi_k(Z > t, F, 6))
    res[name] = {"rr_target": tgt, "lambda": lam, "sim_rr_mean": m, "sim_rr_sd": s, "reached": ok,
                 "within_tolerance": abs(m - tgt) <= 0.3, "rr_sd_single_draw": s,
                 "sim_phi1": float(np.mean(ph1)), "sim_phi6": float(np.mean(ph6)),
                 "trace": [list(x) for x in trace]}
    print(name, tgt, lam, m, s, np.mean(ph1), np.mean(ph6))
fi = impute_fees(F, np.random.default_rng(5))
pi = np.isin(fi, ["lt_100", "gte_100"])
res["rr_after_imputation_all_edges"] = one_hop_rr(pi, F["child"], F["parent"])[0]
res["imputed_counts"] = {k: int(np.sum(fi[~obs] == k)) for k in ["none", "lt_100", "gte_100"]}
res["frac_edges_within_branch"] = float(np.mean(F["branch"][F["child"]] == F["branch"][F["parent"]]))
# check that the Gibbs posterior reproduces the observed bucket ordering in quality
Y = sample_latent_given_fees(F, fi, res["main"]["lambda"], np.random.default_rng(3), sweeps=30)
Qy = quality_from_latent(Y)
res["mean_quality_by_bucket_main"] = {k: float(Qy[fi == k].mean()) for k in ["none", "lt_100", "gte_100"]}
res["corr_quality_paid_main"] = float(np.corrcoef(Qy, pi)[0, 1])
Y2 = sample_latent_given_fees(F, fi, res["timing_adjusted"]["lambda"], np.random.default_rng(3), sweeps=30)
Q2 = quality_from_latent(Y2)
res["mean_quality_by_bucket_timing_adjusted"] = {k: float(Q2[fi == k].mean()) for k in ["none", "lt_100", "gte_100"]}
res["corr_quality_paid_timing_adjusted"] = float(np.corrcoef(Q2, pi)[0, 1])
dump("calibration.json", res)
print({k: v for k, v in res.items() if k not in ("main", "timing_adjusted")})
