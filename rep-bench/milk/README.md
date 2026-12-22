# milk: Build-then-milk attacker and the Beta reputation baseline (B2)

Worlds: forest only. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `sim_milk.py`: a ring serves honestly for h rounds at quality q_h, then defects. Mechanisms: standing, review score, Beta reputation with exponential decay (half-life 20 rounds), TrustRank with a fixed set, SybilRank filter.
- `analyze_milk.py`, `analyze_xc.py`, `make_snippet.py`, `figs_xc.py`.

    NPROC=3 A8_SEEDS=20 python -I sim_milk.py --data-dir PATH
    NPROC=3 A8_SEEDS=20 python -I sim_milk.py extra --data-dir PATH
