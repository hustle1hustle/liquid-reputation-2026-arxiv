"""Sensitivity of learner (d) to its three free choices (SYNTHETIC, N = 100, k = 5, D = 0, partition; T = 10^5, 20 seeds).
Run: python -I sens.py"""
import json, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kdistinct as K
N = 100; MU, TOP = K.setup(N); F = K.family(N, 5); out = {"label": "SYNTHETIC sensitivity of learner (d), N=100, k=5, D=0", "results": {}}
b = K.learner(F, MU, TOP, "overlap", 1, 1, 0, "UCB"); out["baseline_UCB_overlap_kd1_m1"] = b; print("UCB overlap kd=1 m=1", b["regret_by_T"][-1], b["slope"])
b = K.learner(F, MU, TOP, "partition", 1, 1, 0, "UCB"); print("UCB partition kd=1 m=1", b["regret_by_T"][-1], b["slope"])
for kd in (2, 5):
    for m in (1, 20):
        for hmin in (2, 4, 8, 16, 32):
            for rho in (0.5, 1.0):
                for filler in (1, 0):
                    r = K.learner(F, MU, TOP, "partition", kd, m, 0, "design", hmin=hmin, rho=rho, filler=filler)
                    key = f"kd={kd},m={m},hmin={hmin},rho={rho},filler={'cyclic' if filler else 'highest_index'}"; out["results"][key] = r
                    print(key, r["regret_by_T"][-1], r["slope"], r["rmse_exposure_aware"][0], r["rmse_release_only_top10pct"][0], r["share_exposures_filler"], flush=True)
json.dump(out, open(os.path.join(K.HERE, "results_sensitivity_design.json"), "w"), separators=(",", ":"))
