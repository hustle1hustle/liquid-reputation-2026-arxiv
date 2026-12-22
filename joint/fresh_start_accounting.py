"""Fixed-policy break-even fees with matching denominators. SIMULATED.

    python -B fresh_start_accounting.py RAW_OUT_DIR [dest_dir]

Reads the stored joint runs (no new simulation). For a fixed simulated policy over H = 200 rounds, with F frauds,
fact spend C, N identities used, M initial identities, value x per fraud:
  s_hat      = sum F / sum N            observed frauds per identity used (all identities; a finite-run mean, no bound)
  f_hat      = sum C / sum N            fact spend per identity used
  fee_all    = (x E F - E C) / E N      break-even fee when EVERY identity is charged (entrant accounting)
                                        = x s_hat - f_hat exactly (ratio of means)
  fee_renew  = (x E F - E C) / E(N - M) break-even fee when only identities beyond the first M are charged
                                        (renewal accounting; undefined when E(N - M) = 0, reported as such)
Both hold the policy and its exposures fixed while the fee varies. Intervals: 95% percentile bootstrap over seeds
(2,000 resamples, statistic recomputed inside each resample, seeds paired across delays).
"""
import os, sys, json
import numpy as np
import analyze_joint as A

RAW = sys.argv[1]
DEST = sys.argv[2] if len(sys.argv) > 2 else "out_review1207"
A.OUT = RAW
NB, X = 2000, 10.0


def boot_fn(fn, n, rng):
    idx = rng.integers(0, n, size=(NB, n))
    v = np.array([fn(i) for i in idx], float)
    v = v[np.isfinite(v)]
    full = fn(np.arange(n))
    if not len(v):
        return [float(full), float("nan"), float("nan")]
    return [float(full), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def arrs(V, key):
    g = lambda f: np.array([V.data[key][s][f] for s in V.seeds], float)
    return dict(F=g("loss") / X, N=g("persons"), M=g("m"), C=g("spend"), pf=g("payoff_free"))


def ratio(num, den):
    return num / den if den > 0 else float("nan")


def stats(d, n, rng):
    o = {}
    o["s_hat"] = boot_fn(lambda i: ratio(d["F"][i].sum(), d["N"][i].sum()), n, rng)
    o["f_hat"] = boot_fn(lambda i: ratio(d["C"][i].sum(), d["N"][i].sum()), n, rng)
    o["fee_all"] = boot_fn(lambda i: ratio(d["pf"][i].mean(), d["N"][i].mean()), n, rng)
    o["fee_renew"] = boot_fn(lambda i: ratio(d["pf"][i].mean(), (d["N"][i] - d["M"][i]).mean()), n, rng)
    o["mean_of_ratios_F_over_N"] = float(np.mean(d["F"] / d["N"]))
    o["N_mean"] = float(d["N"].mean()); o["extra_mean"] = float((d["N"] - d["M"]).mean())
    o["zero_extra_seeds"] = int(np.sum(d["N"] - d["M"] <= 0))
    o["payoff_free_mean"] = float(d["pf"].mean())
    # identity check: fee_all == x s_hat - f_hat
    o["identity_gap"] = float(o["fee_all"][0] - (X * o["s_hat"][0] - o["f_hat"][0]))
    return o


def main():
    rng = np.random.default_rng(0)
    Vs = {tau: A.View(A.load("forest", tau)) for tau in (0, 2, 10)}
    for tau, V in Vs.items():
        main_ = [A.K_(r1=a, r2=b, r3=c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        V.seeds = sorted(set.intersection(*[set(V.data[k]) for k in main_ if k in V.data]))
    seeds = sorted(set.intersection(*[set(V.seeds) for V in Vs.values()]))
    for V in Vs.values():
        V.seeds = seeds
    n = len(seeds)
    R3N = {0: "standing (R3 off)", 1: "Thompson-all", 2: "SUB-200"}
    J = {"n_seeds": n, "x": X}
    md = [f"# Break-even fees with matching denominators (SIMULATED, forest world, {n} seeds, R1 off, R2 on)\n",
          "| attacker | R3 | tau | s_hat = F/N | f_hat = C/N | fee, every identity charged | fee, first M exempt | mean N | mean N - M | seeds with N = M |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    f2 = lambda b: f"{b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]"
    f1 = lambda b: f"{b[0]:.1f} [{b[1]:.1f}, {b[2]:.1f}]"
    for att in ("ring", "zero"):
        for c in (0, 1, 2):
            for tau, V in Vs.items():
                key = A.K_(att=att, r2=1, r3=c) if att != "ring" else A.K_(r2=1, r3=c)
                if not V.has(key):
                    continue
                d = arrs(V, key); o = stats(d, n, rng)
                J[f"{att} R3={c} tau={tau}"] = o
                md.append(f"| {att} | {R3N[c]} | {tau} | {f2(o['s_hat'])} | {f2(o['f_hat'])} | {f1(o['fee_all'])} | {f1(o['fee_renew'])} | "
                          f"{o['N_mean']:.1f} | {o['extra_mean']:.1f} | {o['zero_extra_seeds']} |")
    # paired change of the fees across the delay
    md += ["", "| attacker | R3 | fee_all(10) - fee_all(0), paired | fee_renew(10) - fee_renew(0), paired |", "|---|---|---|---|"]
    for c in (0, 1, 2):
        key = A.K_(r2=1, r3=c)
        if not all(V.has(key) for V in Vs.values()):
            continue
        D = {tau: arrs(V, key) for tau, V in Vs.items()}
        da = boot_fn(lambda i: ratio(D[10]["pf"][i].mean(), D[10]["N"][i].mean()) - ratio(D[0]["pf"][i].mean(), D[0]["N"][i].mean()), n, rng)
        dr = boot_fn(lambda i: ratio(D[10]["pf"][i].mean(), (D[10]["N"][i] - D[10]["M"][i]).mean()) - ratio(D[0]["pf"][i].mean(), (D[0]["N"][i] - D[0]["M"][i]).mean()), n, rng)
        J[f"delta ring R3={c}"] = dict(fee_all=da, fee_renew=dr)
        md.append(f"| ring | {R3N[c]} | {f1(da)} | {f1(dr)} |")
    md.append("\nfee, every identity charged = x s_hat - f_hat exactly (largest absolute gap over cells: "
              f"{max(abs(v['identity_gap']) for k, v in J.items() if isinstance(v, dict) and 'identity_gap' in v):.2e}). "
              "A negative fee means the fixed plan already loses with identities free.\n")
    os.makedirs(DEST, exist_ok=True)
    json.dump(J, open(os.path.join(DEST, "fresh_start_accounting.json"), "w"), indent=1)
    open(os.path.join(DEST, "fresh_start_accounting.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
