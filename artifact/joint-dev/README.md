# Joint development estimates for ring share

`joint-dev.json` contains six levels and two paired interactions at delay 2, R1 off, forest simulation, development seeds 0 through 19. Each triple is [mean, 95% lower endpoint, 95% upper endpoint] in proportions. Multiply by 100 for percentages (levels) or percentage points (interactions). Round once to one decimal place.

In the archived `joint/out/summary_joint.json`, select `forest tau=2`. For levels take `cells_main[key].ring_share`. For interactions take `contrasts_main.ring_share[key].ci`. The output preserves the original keys and numeric tokens. For each R3 rule the interaction mean is its effect with R2 on minus its effect with R2 off. The paired interval comes from the contrast directly. Subtracting marginal interval endpoints does not recover it.

The joint analyzer computes each seed's share as the sum of ring selections divided by the sum of selections in the intent. It uses 2,000 bootstrap resamples over seeds and the 2.5th and 97.5th percentiles of resampled means. The archived analyzer used to produce this extract had SHA-256 `afc08358be80d8f94eab9a6544ffdd6d92ba17ee0cb6670ea71106d1e990b832`. In [the current analyzer](../../joint/analyze_joint.py), see `per_run`, `boot` and `forest_tau` for the same calculations.

## Selecting the baseline

The loader accepts the original 200-round forest series (main, ext, fs and rec) and handles the synthetic series separately. It checks filenames and recorded settings, including the feedback delay when present. Run A, held-out and label variants are separate analyses. Matching repeat runs may add bookkeeping. Conflicting values for the same baseline condition and seed stop the analysis. Run `python3 -B -m unittest joint.test_joint_loader` from the repository root to exercise the selection rules.

Reaggregating the 220 original baseline files produced the same summary bytes with and without 320 additional Run A, label and held-out files in the input directory. The source files are archived separately. The digest check below identifies the summary used for the published extract.

## Verify with Python 3 and the standard library

    python3 -B verify.py
    shasum -a 256 -c SHA256SUMS

To reproduce the extract using your own archive, supply a ZIP containing one summary_joint.json, the joint directory, or the JSON itself. The extractor checks the source SHA-256 stored in the extract. It reads the aggregate only. The archive is separate.

    python3 -B extract.py /path/to/archive.zip > replay.json
    cmp replay.json joint-dev.json

## Run C

    python3 -B verify.py /path/to/artifact/heldout/summary_C.json

Run C reports development summaries alongside held-out estimates. Its development means agree within 1e-15. These intervals differ at display precision.

| Development measure | Joint | Run C dev |
|---|---|---|
| R2 off, TS (%) | [0.5, 1.2] | [0.5, 1.3] |
| R2 on, SUB (%) | [16.5, 25.1] | [16.3, 24.9] |
| TS interaction (pp) | [6.2, 12.9] | [6.1, 12.8] |
| SUB interaction (pp) | [12.4, 20.2] | [12.3, 20.2] |

These checks compare saved aggregates. The exact Run C draw stream and the cause of the endpoint differences cannot be inferred from these summaries. No held-out rows enter this extract.
