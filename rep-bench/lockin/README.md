# lockin: The feedback loop: lock-in, selective labels, price of exploration (B3)

Worlds: both. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `lockin.py [forest|playground]`: parts A (standing, reserved slot 10%, Thompson), B (reserved share sweep), C (head-start randomisation), D (delayed feedback).
- `analyze_lockin.py`: tables, figures, `results_lockin.json`. `show.py` prints headline numbers.

Verified on the synthetic world:

    NPROC=2 LOCK_PARTS=A LOCK_SEEDS=2 LOCK_HORIZON=50 python -I lockin.py playground     # 33 s
    LOCK_PARTS=A LOCK_SEEDS=2 LOCK_HORIZON=50 python -I analyze_lockin.py                  # 2 s

Full design: `NPROC=4 python -I lockin.py playground` (10 seeds, 200 rounds, parts A to D).
