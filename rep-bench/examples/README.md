# examples

`add_mechanism.py`: add a mechanism through the plug-in interface (one registered class with a `score` method and an optional `admit` method) and print its benchmark numbers on the synthetic world, with the black-box attacker (B1, B2 with the share of honest newcomers not listed, B3). `python -I examples/add_mechanism.py` from the package root, 148 s with one process and 3 seeds; `EX_SEEDS=1 EX_HORIZON=20` gives a smoke run. All numbers are SYNTHETIC.

`demo.ipynb` (source `demo.py`): two short demonstrations on the synthetic graph, about three minutes. (1) Spawning 1,110 sub-agents multiplies a target's score 133 times under geometric inheritance and 1.74 times under conserved transport. (2) A new mechanism is added in about fifteen lines and scored with the same black-box attacker, next to the published scorecard. All numbers are SYNTHETIC.
