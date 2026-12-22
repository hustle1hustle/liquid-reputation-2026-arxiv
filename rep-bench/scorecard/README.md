# scorecard: One scorecard across mechanisms (B1 and B3)

Worlds: both. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `scorecard.py [forest|playground]`: B1 (held-out AUC of each mechanism's score for interaction success, and under uniform exposure) and B3 (strictly better newcomers under each mechanism).
- `analyze_scorecard.py`: tables.

    NPROC=4 python -I scorecard.py playground        # synthetic; 2 seeds per mechanism checked against the stored runs
    A7_SEEDS_B1=2 A7_SEEDS_B3=2 A7_HORIZON=50 ...    # smaller runs
