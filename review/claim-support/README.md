# BOND and BASE aggregate checks

Run `python3 -B check.py` here for arithmetic. Analysts with the original archive can run `python3 -B check.py --archive ROOT` to re-extract the same fields and compare all three SHA-256 digests of the original file bytes. Paths under `sha256` in [support.json](support.json) are relative to that root. The archive is separate. These checks do not refit models or recompute intervals.

Decimal strings preserve the aggregate JSON precision. LH3, H3 and H4 list sample size, estimate, lower and upper limits in order.

* **BOND.** In results_lockin.json take means.L3.rec_net minus means.L1.rec_net. Compare with secondary[0] (LH3, 10 paired seeds) to within 0.000000001 credits for floating-point storage. Round the difference and stored limits to whole credits for −6,477 [−7,367, −5,543]. The interval describes a change. The L3 mean alone is about −1,199 credits.
* **BASE.** In R_results.json select the scopes entry with scope equal to x402 (9,538,531 payments). The first three days fields give UTC epoch-day endpoints and inclusive length. 20,791 − 20,749 + 1 gives 43 dates from 23 October through 4 December 2026. The endpoints are partial days (REPORT.md lines 120–125). Daily completeness is unverified. H3 uses n_services, ols_coef_early_repeat and ols_ci. H4 uses n_newcomers, risk_difference and ci. Both intervals lie below zero. The exploratory log_payments and still_paid triples are the rounded coefficients and limits printed in REPORT.md lines 231–232, with no sample count prepended. Both are positive.
* **WEB.** The 473,153 total requires an independent export count. Bucketed profiles and a dated subset cannot recover it.
