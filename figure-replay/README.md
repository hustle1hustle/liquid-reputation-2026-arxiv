# Replay seven paper figures

This kit redraws seven PDFs from stored plotting summaries. It checks the
drawing step. It does not rerun simulations, reconstruct graphs, recompute
confidence intervals or independently validate the numerical results.

## Run

Use Python with NumPy and Matplotlib. For comparison, also install Pillow
and have Poppler's `pdfinfo` and `pdftoppm` on PATH. The comparison was
tested with Python 3.14.6, NumPy 2.5.4, Matplotlib 3.11.2, Pillow 13.0.0
and Poppler 26.03.0. Font and renderer versions can affect pixel equality.

From this directory, choose either invocation.

```sh
python3 -B run.py
python3 -B run.py /path/to/paper-short/figures
```

The optional argument is the directory containing the seven original PDFs.
For each pair the runner requires one page, identical dimensions and exactly
matching RGB pixels at 144 dpi. It reports changed pixel counts and exits
nonzero on a difference or missing reference. PDF metadata and byte hashes
can differ. The comparison uses fresh renders. A successful run replaces
the seven files in `generated/` under the current directory. Cache and
temporary files stay in `.cache/` there.

## Figure inputs

| PDFs | Summary and plotting conventions |
| --- | --- |
| `b2_breakeven.pdf`, `b2_profit_surfaces.pdf` | `b2.json` contains extraction, detection and delay grids, mean profit and break-even ordinates. Mechanism order follows `MAIN` and `BREAK` in `plot_b2.py`. The two categorical positions 2.2 and 0.001/2.2 indicate payment at every probability and at none, respectively. |
| `b3_headstart.pdf`, `b3_discovery.pdf` | `points.json` contains head-start means and intervals, sorted shortlist rounds, matching quality and loss summaries for both worlds. Censoring counts use ten seeds and a 200-round horizon. |
| `fig_toy.pdf` | `toy.json` contains 81 synthetic sweep cells with fraud and break-even summaries. |
| `s9_kdistinct.pdf` | `kdistinct.json` contains 88 labeled points for two families. Each row gives two thresholds, top-tenth RMSE and final regret. The dashed prior RMSE is the stored mean over 20 seeds in `plot_toy.py`. |
| `q3_redesign.pdf` | `q3.json` supplies both worlds. A and B show top-20 shares for history scales 0.1 and 1 and the capped oracle. C and D show 200 rounds of mean cumulative regret and 95% bootstrap bands at scale 1, divided by 1,000 for display. |

Forest panels use summaries of simulations seeded by real data. The
restricted forest and individual records are excluded.

## Checks and attribution

Run `shasum -a 256 -c SHA256SUMS` here to check the packaged files.
Run `python3 -B test_red.py` to compare two clean Q3 renders, then change
one share in memory and require the comparison to detect it.

Copyright 2026 REP Labs. The renderers adapt Liquid Reputation and REP
Bench plotting code to reduced inputs and local PDF output. Source modules
are named in the scripts. See [LICENSE](LICENSE) for Apache 2.0 and
[LICENSE-DATA](LICENSE-DATA) for CC BY 4.0 attribution and changes.
