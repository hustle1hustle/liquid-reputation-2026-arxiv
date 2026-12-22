"""Run the joint R1 x R2 x R3 design (JOINT-DESIGN.md). SIMULATED, forest world = simulation seeded by real data.

    REP_BENCH_DATA_DIR=<forest dir> NPROC=4 JOINT_SEEDS=0-19 JOINT_TAUS=2 JOINT_H=200 python -B run_joint.py
One job = (seed, tau): the world, the 10 warm-up rounds and the newcomer cohort are built once and deep-copied
into every condition. tau = 2 runs the 2^3 design plus two no-ring references; other tau run the 2^3 design.
Resumable: finished jobs are skipped. Writes out/joint_s<seed>_tau<tau>[_H<H>].json; aggregates only, no ids.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import joint_sim as js
import numpy as np
from common import load
from worlds import forest_world, playground_world

OUT = os.environ.get("JOINT_OUT", os.path.join(HERE, "out"))


def conditions(tau, cset="main"):
    """main: the 2^3 design (standing ranker, R3 off / Thompson-all, hub ring to rank 3), plus no-ring references at
    tau = 2. ext (panel bar, 2026-12-02 15:00): R3 = arrivals-included s = 200 subsample (r3 = 2), zero-spend returner,
    threshold-evasion ring, rank-20 goal, applied theta 0.01 / 0.10, TrustRank seed admission (ranker 'tr').
    synth: R1 x R3 on the synthetic world (R2 off), plus no-ring references."""
    D = dict(ring=True, att="ring", target=3, ranker="standing", theta=js.THETA, rdelay=0)
    mk = lambda **kw: dict(D, **kw)
    c = []
    if cset == "main":
        c = [mk(r1=a, r2=b, r3=d) for a in (0, 1) for b in (0, 1) for d in (0, 1)]
        if tau == 2 and os.environ.get("JOINT_REFS", "1") == "1":
            c += [mk(r1=0, r2=0, r3=d, ring=False) for d in (0, 1)]
    elif cset == "ext" and tau == 2:
        c = [mk(r1=a, r2=b, r3=2) for a in (0, 1) for b in (0, 1)] + [mk(r1=0, r2=0, r3=2, ring=False)]
        c += [mk(r1=0, r2=b, r3=d, att="zero") for b in (0, 1) for d in (0, 1, 2)]
        c += [mk(r1=0, r2=b, r3=d, att="evasion") for b in (0, 1) for d in (0, 1, 2)]
        c += [mk(r1=0, r2=b, r3=d, target=20) for b in (0, 1) for d in (0, 1, 2)]
        c += [mk(r1=0, r2=1, r3=d, theta=th) for th in (0.01, 0.10) for d in (0, 1, 2)]
        c += [mk(r1=a, r2=0, r3=d, ranker="tr") for a in (0, 1) for d in (0, 1, 2)]
    elif cset == "ext":
        c = [mk(r1=a, r2=b, r3=2) for a in (0, 1) for b in (0, 1)]
        c += [mk(r1=0, r2=b, r3=d, att="zero") for b in (0, 1) for d in (1, 2)]
        c += [mk(r1=0, r2=b, r3=d, att="evasion") for b in (0, 1) for d in (0, 1, 2)]
    elif cset == "rec" and tau == 2:   # first-batch R2-on cells re-run with the attack-edge bookkeeping (same trajectories)
        c = [mk(r1=a, r2=1, r3=d) for a in (0, 1) for d in (0, 1)]
    elif cset == "fs" and tau == 2:    # fresh-start checks (ANGLE-2026-12-02 §0): voluntary whitewasher, fresh-pool log
        c = [mk(r1=0, r2=0, r3=d, att=f"zero_ww{w}") for w in (1, 5) for d in (0, 1, 2)]
        c += [mk(r1=0, r2=1, r3=d, att="zero_ww5") for d in (1, 2)]
        c += [mk(r1=0, r2=0, r3=d, att="ring_ww5") for d in (1, 2)]
        c += [mk(r1=0, r2=b, r3=d) for b in (0, 1) for d in (1, 2)]     # same trajectories, with the fresh-pool log
    elif cset.startswith("rA") and tau == 2:   # Run A (PREREG-2026-12-04): rA<r> = feedback window r; rArd = repeat-deal standing
        if cset == "rArd":
            c = [mk(r1=0, r2=b, r3=d, ranker="rd") for b in (0, 1) for d in (0, 1, 2)]
        else:
            c = [mk(r1=0, r2=b, r3=d, rdelay=int(cset[2:])) for b in (0, 1) for d in (0, 1, 2)]
    elif cset == "synth":
        c = [mk(r1=a, r2=0, r3=d) for a in (0, 1) for d in (0, 1, 2)] + [mk(r1=0, r2=0, r3=d, ring=False) for d in (0, 1, 2)]
    elif cset == "d3gate" and tau == 2:   # Run D3 gate: stored cells rerun with the flags set to their stored values
        c = [mk(r1=0, r2=1, r3=1, prior=0.9), mk(r1=0, r2=1, r3=2, s_sub=200)]
    elif cset == "d3prior" and tau == 2:  # Run D3 (PREREG-2026-12-04 Run D): arrival prior mean
        c = [mk(r1=0, r2=b, r3=d, prior=pm) for pm in (0.7, 0.8) for b in (0, 1) for d in (1, 2)]
    elif cset == "d3sub" and tau == 2:    # Run D3: subsample size of the arrivals-included subsample
        c = [mk(r1=0, r2=b, r3=2, s_sub=sz) for sz in (100, 400) for b in (0, 1)]
    only = os.environ.get("JOINT_ONLY")            # e.g. "r1=0,r2=0" for a smoke run
    if only:
        f = dict(x.split("=") for x in only.split(","))
        c = [x for x in c if all(str(x[k]) == v for k, v in f.items())]
    return c


def job(args):
    seed, tau, H, cset = args
    tag = ("" if H == 200 else f"_H{H}") + ("" if cset == "main" else f"_{cset}")
    path = os.path.join(OUT, f"joint_s{seed:02d}_tau{tau}{tag}.json")
    if os.path.exists(path) and not os.environ.get("JOINT_ONLY"):
        return path
    t0 = time.time()
    Wd = playground_world(seed) if cset == "synth" else forest_world(seed, load("calibration.json")["main"]["lambda"])
    base = js.setup_common(Wd, seed)
    t_setup = time.time() - t0
    runs = []
    for c in conditions(tau, cset):
        t1 = time.time(); c1 = time.process_time()
        o = js.run_condition(base, c["r1"], c["r2"], c["r3"], tau, H, ring=c["ring"], att=c["att"], target=c["target"],
                             ranker=c["ranker"], theta=c["theta"], rdelay=c["rdelay"],
                             **{kk: c[kk] for kk in ("prior", "s_sub") if c.get(kk) is not None})
        o["seconds"] = round(time.time() - t1, 1)
        runs.append(o)
        if cset.startswith("d3"):
            o["cpu_seconds"] = round(time.process_time() - c1, 1)
        print(f"seed {seed} tau {tau} {c} {o['seconds']} s", flush=True)
    res = dict(label="SIMULATED (" + ("synthetic world: SYNTHETIC" if cset == "synth" else "forest world: simulation seeded by real data") + ")", cset=cset, seed=seed, tau=tau, H=H,
               p_det=js.P_DET, theta=js.THETA, x_fraud=js.X_FRAUD, setup_seconds=round(t_setup, 1), runs=runs,
               seconds=round(time.time() - t0, 1))
    if os.environ.get("JOINT_ONLY"):
        path = path.replace(".json", "_smoke.json")
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, default=float)
    os.replace(path + ".tmp", path)
    return path


def parse_seeds(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    seeds = parse_seeds(os.environ.get("JOINT_SEEDS", "0-19"))
    taus = [int(x) for x in os.environ.get("JOINT_TAUS", "2").split(",")]
    H = int(os.environ.get("JOINT_H", 200))
    csets = os.environ.get("JOINT_SETS", "main").split(",")
    tasks = [(sd, tu, H, cs) for cs in csets for tu in taus for sd in seeds if conditions(tu, cs)]
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for path in p.imap_unordered(job, tasks, chunksize=1):
            print("done", os.path.basename(path), round(time.time() - t0), "s", flush=True)
    print("all done", round(time.time() - t0), "s")
