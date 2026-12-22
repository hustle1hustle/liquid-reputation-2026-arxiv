# baselines: Trusted-seed baselines

Worlds: both / forest. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `q1_baselines.py`: static acquisition cost under TrustRank (fixed set and open seed rules) and EigenTrust. `--worlds playground` runs without private data (verified: `python -I -B q1_baselines.py --seeds 2 --nproc 2 --worlds playground`, 5 s). `--dry-run` prints the plan and runs a toy check.
- `sybilrank_batches.py`: SybilRank on the real invite forest (forest only, aggregates only).
