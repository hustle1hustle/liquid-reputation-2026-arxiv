"""Q1 with a flat price per attack edge, derived from the stored per-seed Q1 runs (no new simulation).

For each seed, the attacker picks g in the computed grid {0, 10, 100} and pays the stored minimum
seed-mass spend at that g plus pi * g. Because g is restricted to the grid, the result is an upper
bound on the least total cost. Output: out/edge_price_q1.json.
usage: python -I -B edge_price_q1.py
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "out", "raw_q1_forest.json")
OUT = os.path.join(HERE, "out", "edge_price_q1.json")
PIS = [0, 0.1, 0.5, 1, 5, 10]
GS = [0, 10, 100]


def boot(x, n=10000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)), "n": len(x)}


def main():
    runs = json.load(open(RAW))["runs"]
    res = []
    for rule in ("a", "b", "c"):
        for c in (1, 10, 50):
            for pi in PIS:
                tot, gch = [], []
                for r in runs:
                    cell = {e["g"]: e["spend_top1"] for e in r["q1"]
                            if e["rule"] == rule and e["w"] == 0.5 and e["m"] == 10
                            and e["c_low"] == c and e["c_soc"] == c}
                    best = min((cell[g] + pi * g, g) for g in GS if cell.get(g) is not None)
                    tot.append(best[0])
                    gch.append(best[1])
                res.append({"rule": rule, "w": 0.5, "m": 10, "c_low": c, "c_soc": c, "edge_price": pi,
                            "total_top1": boot(tot), "g_chosen": {str(g): gch.count(g) for g in GS}})
    json.dump({"label": "simulation seeded by real data (derived from raw_q1_forest.json)",
               "note": "g restricted to {0, 10, 100}: upper bound on least total cost",
               "rows": res}, open(OUT, "w"), indent=1)
    for e in res:
        if e["rule"] == "b":
            t = e["total_top1"]
            print(e["c_low"], e["edge_price"], round(t["mean"], 2), round(t["lo"], 2), round(t["hi"], 2), e["g_chosen"])


if __name__ == "__main__":
    main()
