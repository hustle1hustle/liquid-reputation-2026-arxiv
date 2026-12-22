# R1 on standing itself

Standing with conserved transport whose seed mass counts only principals with attested mass of at least 2, run
through the plug-in scorecard with the black-box attacker next to plain standing on the same seeds; the paired ratio
of r* is bootstrapped by seed. Plan: the amendment of 24 November 2026 in [PROTOCOL.md](../PROTOCOL.md).

    NPROC=2 python -I r1_standing/run.py playground
    NPROC=2 python -I r1_standing/run.py forest --data-dir PATH     # the forest needs the private data

The price of losing standing is `milk/analyze_lose.py`, run after `milk/sim_milk.py`.
