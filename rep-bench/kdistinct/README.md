# kdistinct: Cohort release rule with k distinct agents per publication (Section 9)

Worlds: synthetic. See the top-level `README.md` for the data arguments and `CLAIMS-AND-LIMITATIONS.md` for what the numbers mean.

- `kd.c`: the simulator core; compiled on first use with `cc` (Accelerate on macOS; the link line for other systems is untested).
- `kdistinct.py N [quick]`, `sens.py`, `make_outputs.py`, `summary.py`.

Verified: `python -I kdistinct.py 30 quick` (16 s). Full: `python -I kdistinct.py 30` and `100`, then `python -I make_outputs.py`.
