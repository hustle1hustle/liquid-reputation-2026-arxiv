"""Print the abstract's held-out headline numbers from the stored Run C aggregate.

summary_C.json is the output of the Run C analysis (tau = 2, held-out seeds 100-119).
Each entry is [point estimate, lower, upper]; the abstract reports the point estimate in points.
Run from this folder: python3 heldout-recompute.py
"""
import json

c = json.load(open("summary_C.json"))
for rule in ("TS-all", "SUB-200"):
    point, lo, hi = c[f"tau2 I23 {rule} ring_share"]["heldout"]
    print(f"I23 {rule} held-out: +{point*100:.1f} pp  [{lo*100:.1f}, {hi*100:.1f}]")
