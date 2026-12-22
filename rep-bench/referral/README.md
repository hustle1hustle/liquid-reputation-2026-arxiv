# referral: Referral-tree baselines, price sensitivity, prior sensitivity

Worlds: forest (mostly). See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `q1_referral.py`: referral-tree reward rules against the paper's transport rules (forest).
- `d_dollar.py`: acquisition cost on a fine price grid (forest).
- `run_q3_r4.sh`, `q3_r4_analyze.py`, `check_q3_default.py`: prior sensitivity and spectral width sweep for the newcomer design; `WORLDS=playground zsh run_q3_r4.sh` runs the synthetic world only (not verified in the clean-copy test).
- `spectral_diag.py`: diagnostics of the spectral basis.
- `c2_instance.py`: simulated bandit instances on the real graph (forest).
