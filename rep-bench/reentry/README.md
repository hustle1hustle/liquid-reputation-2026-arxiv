# reentry: Detection, revocation and re-entry inside the loop (B2)

Worlds: forest only. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `sim_reentry.py`: the repeated attack with re-entry; identities bound to persons (finite supply of identities per attacker) against unlimited supply.
- `analyze_reentry.py`, `report.py`, `make_snippet.py`, `figs_reentry.py`.

    NPROC=4 A5_SEEDS=20 python -I sim_reentry.py --data-dir PATH
    python -I analyze_reentry.py && python -I make_snippet.py
