# results

`paper_tables/`: the result tables of the paper as CSV, one file per LaTeX table label, cut from the paper's own tables. `INDEX.csv` gives, per label, the table number, the section file, the data label and the caption. The data label is REAL DATA, SIMULATION SEEDED BY REAL DATA or SYNTHETIC; tables with one half per world carry both labels, and the tables that mix a real graph with simulated or synthetic content say so.

These are aggregates only. Every real-data cell covers at least five users. Cells are strings as printed in the paper (intervals in brackets, thousands separators). Tables of the paper that the harness does not produce (descriptive tables and the real-data analyses of Section 5) are not included.

One exception to "what the package produces": the four tables of the plug-in scorecard (`scorecardpublic`, `scorecardpublicb2`, `scorecardforestbb`, `scorecardforestbbb2`) are here as printed in the paper build of 2026-11-11, which shows the first run of the plug-in scorecard. The package has since been changed (honest newcomers in the attack world, a control mechanism, the attacker's goal chosen among four ranks, a repaired information barrier), so `scripts/scorecard_synthetic.sh` no longer produces those cells; `REPRODUCE.md`, group I, gives the numbers it produces now.

The synthetic-world tables were computed on the graph in `data/synthetic/` (see `DATASHEET.md`). `REPRODUCE.md` at the top of the package says which tables can be regenerated from the package and how to compare.
