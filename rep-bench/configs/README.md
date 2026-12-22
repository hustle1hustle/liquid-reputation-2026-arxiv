# configs

- `calibration.json`: the two published values of the latent correlation chi for the forest world (main and sensitivity). `core/common.py` reads it when `core/out/calibration.json` does not exist.
- `seeds_and_grids.json`: fixed seeds, random streams and configuration grids of the reported runs, collected from the code. The code is authoritative. The entries `plugin_scorecard` and `blackbox_validation` give the settings of the plug-in scorecard (rings, goals, honest newcomers, the control) and of the validation of the black-box attacker; `manyarm` those of the many-arm table.
