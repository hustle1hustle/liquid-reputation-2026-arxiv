# bandits: Bandits on the real graph; cohort-only feedback

Worlds: forest / synthetic. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `exp4_op3_cohort_sim.py`: SYNTHETIC. Bandit with cohort-only feedback; identifiability and differencing audit of each cohort family. Verified: `COHORT_SEEDS=3 python -I exp4_op3_cohort_sim.py` (14 s; 20 seeds in the paper, 75 s).
- `common.py`, `exp1_smoothness.py`, `exp2_bandits.py`, `exp2_controls.py`: smoothness of payment on the invite forest and simulated graph bandits on its largest pooled tree (forest).
  Order: `python -I exp2_bandits.py tune`, then `pooled`, `large`, `sybil`, then `exp2_controls.py`.
- `make_tables.py`: renders tables from the result JSON files.

Run from inside this directory (the scripts import `common` from the working directory).
