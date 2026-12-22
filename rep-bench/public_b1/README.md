# B1 on public rating networks (Bitcoin OTC and Alpha)

Reproduces the public B1 table of the paper (Appendix D). The plan is the amendment of 24 November 2026 in
[PROTOCOL.md](../PROTOCOL.md).

1. Download `soc-sign-bitcoinotc.csv.gz` and `soc-sign-bitcoinalpha.csv.gz` from SNAP
   (https://snap.stanford.edu/data/soc-sign-bitcoin-otc.html and soc-sign-bitcoin-alpha.html) into one
   directory.
2. Run, with thread caps at 1:
   `python run_b1_bitcoin.py --data <that directory> --out <output directory>`
   (needs pandas, numpy, scikit-learn, scipy, networkx).

The script writes RESULTS.md and results.json with every cut-off, interval and verdict.
