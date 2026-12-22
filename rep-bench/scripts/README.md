# scripts

`quick_synthetic.sh`: runs the verified synthetic-world checks in order (attack profit, lock-in, three cohort-feedback simulators, a one-seed run of the example). About 2 minutes with 2 processes: 73 s were measured before the example grew (it now runs four sets of rings, with the attacker's queries in child processes, and the honest newcomers of the attack world); its one-seed run alone takes 48 s now (the script as a whole has not been timed again). `sh scripts/quick_synthetic.sh` from anywhere; set `PYTHON` to choose the interpreter.

`scorecard_synthetic.sh`: the public scorecard. Every registered mechanism (13) and one control, the black-box attacker, B1, B2 and B3 on the synthetic graph, 20 seeds. Writes `plugin/out/scorecard_playground.csv`, `results_scorecard_playground.json`, `snippet_scorecard_public.tex` and `scorecard_playground.md`. Runtime and expected output: `REPRODUCE.md`, group I. `SC_SEEDS=2 SC_HORIZON=20 sh scripts/scorecard_synthetic.sh` is a short run (about 8 minutes at 2 processes). Arguments are passed on, so `--out DIR` writes elsewhere.

`limits_synthetic.sh`: the named limits of the interface (`tab:limits`): every rule of `plugin/limits.py` plus a random-half control, against the audit's 16 ring variants, 2 seeds, one process (24 minutes measured with one other job running). Prints per rule the variants never selected through the ranking and the share of honest newcomers' rounds not listed. `--out F.json` keeps the numbers.

`probe_synthetic.sh`: the synthetic half of the probe table (`tab:probe`), 60 views, one process (9 minutes measured with two other jobs running); writes `plugin/out/probe_playground.json` and `plugin/out/snippet_probe.tex`.
