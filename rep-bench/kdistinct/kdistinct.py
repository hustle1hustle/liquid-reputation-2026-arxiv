"""Work package A9 (SYNTHETIC): the k-distinct release rule of Problem OP2 in the exposure model.

Extends cohort_feedback/part3c_tradeoff.py (same agents, same cohort families, same UCB index, same seeds for mu).
Release rule: cohort j keeps the running sum and count of the outcomes of its members' exposures. They are
republished only when, since the cohort's last publication, at least k_d distinct members (min(k_d, cohort size))
and at least m exposures have accrued; until then the publication is frozen. A publication closed at round t is
visible from round t+D+1. Every cohort has its own window (part3c refreshed all cohorts every m exposures globally).

Run:  OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -I kdistinct.py N     (N = 30 or 100)
then: python -I make_outputs.py
The C core kd.c is compiled on first use (cc -O2, Accelerate LAPACK)."""
import sys, os, json, time, subprocess, ctypes, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KM = 12
so = os.path.join(HERE, "kd.so")
if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(os.path.join(HERE, "kd.c")):
    subprocess.check_call(["cc", "-O2", "-shared", "-fPIC", os.path.join(HERE, "kd.c"), "-o", so]
                          + (["-framework", "Accelerate"] if sys.platform == "darwin" else ["-llapack", "-lblas", "-lm"]))   # non-macOS link line untested
lib = ctypes.CDLL(so); P = ctypes.c_void_p; I = ctypes.c_int
lib.run.argtypes = [I, I, I, P, P, I, P, I, I, I, I, I, I, ctypes.c_double, I, I, I, P, ctypes.c_uint64, I, P, P, P, P, P, P, P]
S = 20; TS = [1000, 3000, 10000, 30000, 100000]; LAM = 1.0

def setup(N):
    MU = np.ascontiguousarray(np.stack([np.random.default_rng(s).random(N) for s in range(S)]))  # as part3c
    TOP = np.argsort(-MU, 1)[:, :int(np.ceil(0.1 * N))]
    return MU, TOP

def family(N, k):  # identical draws to part3c_tradeoff.family
    rng = np.random.default_rng([42, N, k]); nb = N // k; parts = np.array_split(rng.permutation(N), nb)
    blk = np.empty(N, int)
    for b, pz in enumerate(parts): blk[pz] = b
    while True:
        H = np.zeros((2 * N, N)); rows = [list(pz) for pz in parts]
        for b, pz in enumerate(parts): H[b, pz] = 1
        for r in range(nb, 2 * N):
            c = rng.choice(N, k, replace=False); H[r, c] = 1; rows.append(list(c))
        if np.linalg.matrix_rank(H) == N: break
    memb = np.full((2 * N, KM), -1, np.int32); size = np.zeros(2 * N, np.int32)
    for j, r in enumerate(rows): memb[j, :len(r)] = r; size[j] = len(r)
    return dict(N=N, k=k, nb=nb, blk=blk, H=H, Hpinv=np.linalg.pinv(H), memb=memb, size=size)

def sim(F, MU, fam, kd, m, D, policy, T, horizons, seed, holdfix=1, filler=0, rho=0.5, hmin=2):
    N = F["N"]; nb = F["nb"]; J = nb if fam == "partition" else 2 * N
    memb = np.ascontiguousarray(F["memb"][:J]); size = np.ascontiguousarray(F["size"][:J]); ts = np.array(horizons, np.int32); n = len(ts)
    reg = np.zeros((S, n)); est = np.zeros((S, n, N)); var = np.zeros((S, n, N)); Sp = np.zeros((S, n, J)); npb = np.zeros((S, n, J)); npl = np.zeros((S, n, N)); dg = np.zeros((S, 3))
    use_full = int(fam == "overlap" and policy in (0, 1))
    p = lambda a: a.ctypes.data_as(P)
    lib.run(N, J, nb, p(memb), p(size), S, p(MU), kd, m, D, policy, holdfix, filler, rho, hmin, T, n, p(ts), seed, use_full, p(reg), p(est), p(var), p(Sp), p(npb), p(npl), p(dg))
    return reg, est, Sp, npb, npl, dg

def third_party(F, fam, Sp, npb):
    """Release-only third party, two attacks. decode (overlap only): pseudo-inverse decoding of the latest published sums and
    counts (exact when all cohorts publish together, approximate when publications are stale). cohort_mean: the published
    mean of the agent's partition cohort. final() reports the better of the available attacks per metric."""
    if fam == "overlap":
        n = np.maximum(npb @ F["Hpinv"].T, 0); s = np.clip(Sp @ F["Hpinv"].T, 0, n); return (s + 0.5) / (n + 1)
    return ((Sp + 0.5) / (npb + 1))[:, F["blk"]]

def sm(v, d=4):
    v = np.asarray(v, float); return [round(float(v.mean()), d), round(float(np.quantile(v, .025)), d), round(float(np.quantile(v, .975)), d), round(float(1.96 * v.std(ddof=1) / np.sqrt(len(v))), d)]

def rm(e, MU, TOP):
    d = e - MU; return np.sqrt((d ** 2).mean(1)), np.sqrt((np.take_along_axis(d, TOP, 1) ** 2).mean(1))

def final(F, MU, TOP, fam, est, Sp, npb, npl, dg):
    nb = F["nb"]; B1 = TOP[:, :1]; ea, eat = rm(est, MU, TOP); _, ea1 = rm(est, MU, B1)
    att = {"cohort_mean": third_party(F, "partition", Sp[:, :nb], npb[:, :nb])}  # the partition cohorts are part of both families
    if fam == "overlap": att["decode"] = third_party(F, fam, Sp, npb)
    r = {a: (rm(e, MU, TOP), rm(e, MU, B1)[1]) for a, e in att.items()}
    pick = lambda f: min(r, key=lambda a: f(r[a]).mean())  # the better of the attacks, chosen per metric by mean RMSE
    a_all = pick(lambda v: v[0][0]); a_top = pick(lambda v: v[0][1]); a_one = pick(lambda v: v[1])
    tp = r[a_all][0][0]; tpt = r[a_top][0][1]; tp1 = r[a_one][1]
    return {"rmse_exposure_aware": sm(ea), "rmse_exposure_aware_top10pct": sm(eat), "rmse_exposure_aware_best_agent": round(float(ea1.mean()), 4),
            "rmse_release_only": sm(tp), "rmse_release_only_top10pct": sm(tpt), "rmse_release_only_best_agent": round(float(tp1.mean()), 4),
            "release_only_attack_used_all_top10_best": [a_all, a_top, a_one],
            "release_only_by_attack_all_top10": {a: [round(float(v[0][0].mean()), 4), round(float(v[0][1].mean()), 4)] for a, v in r.items()},
            "share_exposures_published": round(float((npb[:, :F["nb"]].sum(1) / npl.sum(1)).mean()), 4),
            "share_exposures_filler": round(float(dg[:, 0].mean()), 4), "partition_publications": round(float(dg[:, 1].mean()), 1), "longest_partition_window": round(float(dg[:, 2].mean()), 1)}

def slope(regs):
    return round(float(np.polyfit(np.log(TS), np.log([max(r[0], 1e-9) for r in regs]), 1)[0]), 3)

def learner(F, MU, TOP, fam, kd, m, D, name, **kw):
    k = F["k"]
    if name == "ETC":
        regs = []
        for T in TS:
            reg, est, Sp, npb, npl, dg = sim(F, MU, fam, kd, m, D, 0, T, [T], 1000 + k)
            regs.append(sm(reg[:, 0], 1))
        out = final(F, MU, TOP, fam, est[:, 0], Sp[:, 0], npb[:, 0], npl[:, 0], dg)
    else:
        pol, seed, opt = {"UCB": (1, 2000, {}), "UCB_hold": (2, 3000, dict(holdfix=1, filler=0)), "design": (2, 4000, dict(holdfix=0, filler=1, rho=0.5))}[name]
        opt.update(kw)
        reg, est, Sp, npb, npl, dg = sim(F, MU, fam, kd, m, D, pol, TS[-1], TS, seed + k, **opt)
        regs = [sm(reg[:, i], 1) for i in range(len(TS))]
        out = final(F, MU, TOP, fam, est[:, -1], Sp[:, -1], npb[:, -1], npl[:, -1], dg)
    return {"regret_by_T": regs, "slope": slope(regs), **out}

def design_audit(k, kd, m):
    """Rank of the window-composition matrix of one cohort (size k). Learner (d): k successive windows, focus = each member
    once, h = max(2, m-kd+1) exposures of the focus, kd-1 fillers in cyclic rotation. Uniform cycling with kd = k gives
    windows proportional to the all-ones vector (rank 1)."""
    h = max(2, m - kd + 1); R = np.zeros((k, k))
    for w in range(k):
        R[w, w] = h; got = 0; s = 0
        while got < kd - 1:
            i = (w + s) % k; s += 1
            if i != w: R[w, i] = 1; got += 1
    sv = np.linalg.svd(R, compute_uv=False)
    return {"hold": h, "rank_designed": int(np.linalg.matrix_rank(R)), "min_singular_value": round(float(sv[-1]), 3), "condition_number": round(float(sv[0] / sv[-1]), 2), "rank_uniform_cycling_kd_eq_k": 1}

if __name__ == "__main__":
    N = int(sys.argv[1]); quick = len(sys.argv) > 2; t0 = time.time(); MU, TOP = setup(N)
    out = {"label": "SYNTHETIC cohort-release simulator, exposure model, k-distinct release rule", "N": N, "seeds": S, "horizons": TS, "ridge": LAM,
           "interval_format": "[mean, q025 over seeds, q975 over seeds, 1.96 * standard error of the mean]",
           "seeds_note": "mu: numpy default_rng(s), s = 0..19; outcomes: splitmix64 seeded by (1000 ETC, 2000 UCB, 3000 UCB_hold, 4000 design) + k and the seed index; families: default_rng([42, N, k])",
           "prior_rmse": 0.2887, "results": {}, "design_audit": {}}
    for k in ((5,) if quick else (3, 5, 10)):
        F = family(N, k)
        for kd in sorted({1, 2, 3, 5, k} & set(range(1, k + 1))):
            for m in (1, 5, 20):
                out["design_audit"][f"k={k},kd={kd},m={m}"] = design_audit(k, kd, m)
                for D in ((0,) if quick else (0, 100)):
                    for fam in ("overlap", "partition"):
                        key = f"N={N},k={k},kd={kd},m={m},D={D},{fam}"
                        res = {nm: learner(F, MU, TOP, fam, kd, m, D, nm) for nm in ("ETC", "UCB", "UCB_hold", "design")}
                        out["results"][key] = res; out["runtime_s"] = round(time.time() - t0, 1)
                        print(key, {l: (v["regret_by_T"][-1][0], v["slope"], v["rmse_exposure_aware"][0], v["rmse_release_only"][0], v["rmse_release_only_top10pct"][0]) for l, v in res.items()}, round(time.time() - t0), flush=True)
                        if not quick: json.dump(out, open(os.path.join(HERE, f"results_kdistinct_N{N}.json"), "w"), separators=(",", ":"))
