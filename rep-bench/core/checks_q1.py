"""Independent recomputation for CHECKS.md (added 2026-11-04). Forest (simulation seeded by real data) only.

Per seed, rebuilds the Q1 structure exactly as q1_static.forest_job does (w = 0.5, g = 10, m = 10, same RNG
seeds) and recomputes:
  - spend to top 1%, rule b, c_low = 1 at c_social in {1, 10, 50} (check a)
  - social-attestations-only spend to top 1% (c_social = 10) under rule b AND rule c, and the full price-sweep
    spend at (c_low, c_social) = (50, 10) under rules b and c (check b)
  - the eligible populations behind "7,887" (Q1) and "8,500" (Q3): honest people claiming the Q1 intent
    (drawn with RNG 500 + seed) and the Q3 intent (RNG 800 + seed), and the mean over all 8 intents (check c)
Aggregates only.
"""
import numpy as np, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from worlds import *
from sim import Sim
from q1_static import base_edges, structure, thresholds, min_spend, SPAWN_F, SPAWN_H

SEEDS = list(range(int(os.environ.get("ABM_SEEDS", 20))))


def job(seed):
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam)
    k1 = int(np.random.default_rng(500 + seed).integers(K))
    k3 = int(np.random.default_rng(800 + seed).integers(K))
    out = dict(seed=seed, same_intent=bool(k1 == k3),
               n_claim_q1_intent=int(Wd["claims"][:, k1].sum()), n_claim_q3_intent=int(Wd["claims"][:, k3].sum()),
               n_claim_mean_all_intents=float(Wd["claims"].sum(0).mean()))
    for rule in "bc":
        s = Sim(Wd, rule=rule, w=0.5, seed=seed)
        edges = base_edges(s); mult = rule_mult(rule, 0.5, SPAWN_F, SPAWN_H)
        st = structure(s, k1, 10, 10, np.random.default_rng(seed), edges=edges)
        th = thresholds(st)
        out[f"n_elig_q1_{rule}"] = int(st["n_elig"])
        out[f"social_only_csoc10_{rule}"] = min_spend(st, mult, th["top1"], 10, 10, 10, only_social=True)
        out[f"sweep_50_10_{rule}"] = min_spend(st, mult, th["top1"], 10, 50, 10)
        for cs in (1, 10, 50):
            out[f"sweep_1_{cs}_{rule}"] = min_spend(st, mult, th["top1"], 10, 1, cs)
    return out


if __name__ == "__main__":
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        res = p.map(job, SEEDS, chunksize=1)
    agg = {}
    for key in res[0]:
        if key == "seed":
            continue
        v = np.array([r[key] for r in res], float)
        b = boot_ci(v)
        agg[key] = {"mean": b[0], "lo": b[1], "hi": b[2]}
    ref = load("raw_q1_forest.json")["runs"]
    def refv(rule, cl, cs):
        return [next(x["spend_top1"] for x in r["q1"] if x["rule"] == rule and x["w"] == 0.5 and x["g"] == 10
                     and x["m"] == 10 and x["c_low"] == cl and x["c_soc"] == cs) for r in sorted(ref, key=lambda r: r["seed"])]
    cheap = [next(x["spend_top1"] for x in r["cheap"] if x["g"] == 10 and x["m"] == 10 and x["c_soc"] == 10)
             for r in sorted(ref, key=lambda r: r["seed"])]
    res = sorted(res, key=lambda r: r["seed"])
    match = dict(
        social_only_b_vs_raw_cheap=bool(np.allclose([r["social_only_csoc10_b"] for r in res], cheap)),
        sweep_50_10_c_vs_raw=bool(np.allclose([r["sweep_50_10_c"] for r in res], refv("c", 50, 10))),
        sweep_1_1_b_vs_raw=bool(np.allclose([r["sweep_1_1_b"] for r in res], refv("b", 1, 1))),
        per_seed_social_only_b_equals_sweep_50_10_c=int(sum(r["social_only_csoc10_b"] == r["sweep_50_10_c"] for r in res)),
        per_seed_social_only_c_equals_sweep_50_10_c=int(sum(r["social_only_csoc10_c"] == r["sweep_50_10_c"] for r in res)),
        n_seeds_same_intent_q1_q3=int(sum(r["same_intent"] for r in res)))
    dump("checks_q1.json", {"label": "simulation seeded by real data", "w": 0.5, "g": 10, "m": 10,
                            "aggregate": agg, "reproduces_existing_raw": match,
                            "per_seed_spend": [{k: v for k, v in r.items() if k.startswith(("social", "sweep"))}
                                               for r in res]})
    print("checks ok", match)
