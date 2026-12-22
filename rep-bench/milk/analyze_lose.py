"""The price of losing standing (PROTOCOL.md, amendment of 24 November 2026, later). SIMULATION SEEDED BY REAL DATA.

Post-processing of the build-then-milk runs of sim_milk.py (milk/out, 20 seeds, forest world); no new simulation.
A ring that served honestly for h rounds (success probability q_h = 0.9) earns a margin e per honest selection if it
keeps serving. With the acquisition cost sunk at the moment of defection, defecting pays only if

    x E[N_fraud] > e s_h * 40 + c_w (wash spend in the fraud phase),

s_h = the ring's honest selections per round over its last five honest rounds, 40 = rounds after defection.
Break-even value per fraud, in units of c: r_lose = (e/c s_h 40 + (c_w/c) W_f) / E[N_fraud], ratio of seed means,
95% percentile bootstrap over seeds (2,000 resamples, seed 0). e/c in {0.01, 0.1, 1} is a stated price.
For reference, r* of the same ring counting its acquisition cost and no honest margin is printed next to it.
Usage: python analyze_lose.py      Writes results_lose.json and summary_lose.txt.
"""
import os, sys, json, glob
HERE = os.path.dirname(os.path.abspath(__file__))
A8 = HERE
sys.path[:0] = [HERE, os.path.join(HERE, "..", "attack_profit"), os.path.join(HERE, "..", "core")]
import numpy as np
import analyze_milk as am

P = [0.1]; TAU = [0, 2, 10]; HOR = am.HOR; NB = 2000
E_C = [0.01, 0.1, 1.0]
MECHS = [("standing, conserved transport", "conserved", 0.0), ("review score, wash at 0.01c", "review", 0.01),
         ("Beta reputation, wash at 0.01c", "beta", 0.01)]


def main():
    raws = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(A8, "out", "raw_milk_seed*.json")))]
    S = len(raws); idx = np.random.default_rng(0).integers(0, S, size=(NB, S))
    res, L = {}, ["SIMULATION SEEDED BY REAL DATA, forest world, %d seeds, p = 0.1, q_h = 0.9" % S]
    for label, mech, cw in MECHS:
        for h in (20, 50):
            o = am.collect(raws, mech, h, 0.9, P, TAU)
            sh = o["sel_h_last5"]
            for j, tau in enumerate(TAU):
                E = o["E"][:, 0, j]; Wf = o["Wf"][:, 0, j]
                ref = am.ratio(o["C"] + cw * (o["Wh"] + Wf), E, idx)
                row = dict(mech=label, h=h, tau=tau, honest_sel_per_round=am.ci(sh, idx), E_fraud=am.ci(E, idx),
                           r_star_acquisition=ref)
                for e in E_C:
                    row[f"r_lose_e{e}"] = am.ratio(e * sh * HOR + cw * Wf, E, idx)
                res[f"{mech}_h{h}_tau{tau}"] = row
                f = lambda d: "never" if d is None else f"{d['mean']:.2f} [{d['lo'] if d['lo'] is not None else float('nan'):.2f}, {d['hi'] if d['hi'] is not None else float('nan'):.2f}]"
                L.append(f"{label:34s} h={h:2d} tau={tau:2d}  s_h={row['honest_sel_per_round']['mean']:.1f}  "
                         f"E[N_fraud]={row['E_fraud']['mean']:.1f}  r*(acq)={f(ref)}  " +
                         "  ".join(f"r_lose(e={e}c)={f(row[f'r_lose_e{e}'])}" for e in E_C))
    json.dump(res, open(os.path.join(HERE, "results_lose.json"), "w"), indent=1)
    open(os.path.join(HERE, "summary_lose.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
