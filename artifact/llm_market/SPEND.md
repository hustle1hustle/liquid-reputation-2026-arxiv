# Small-market API spend

The reported list-price estimate sums three ledger readings rounded separately to cents (decimal half-up). The cumulative ledger at confirmation contributes USD 136.13, taste USD 4.55 and lock-in USD 31.19, giving **USD 171.87**. Summing the exported decimals first gives USD 171.864704600022001, or USD 171.86 rounded once. The pilot reading was an earlier cumulative snapshot. Calibration and pilot are included in the study scope and have no separate addends.

Each key in `spend.json` under `ledger_usd` comes from the same field of `results_<key>.json`. Decimal strings preserve source precision. Run `python3 -B verify_spend.py` here to check the arithmetic and the shipped confirmatory reading. Run `python3 -B test_spend.py` for regression tests. The two other readings are published as aggregates here. The verifier checks them against fixed values. It cannot independently reconstruct ledger entries, stage membership or provider billing.

The confirmatory runs sum to about USD 417.52 in `per_run.*.usd_total`. Each market assigns the original work cost whenever a response is reused across cells. A cache hit reuses the result and bypasses a new API charge. Summing these per-use costs therefore counts repeated use, while the ledger accumulates calls at list price.
