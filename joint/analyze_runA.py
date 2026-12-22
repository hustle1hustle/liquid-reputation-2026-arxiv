"""Run A analysis (PREREG-2026-12-04.md, section Run A, worker specification). SIMULATED: forest world = simulation
seeded by real data. Aggregates only, no ids.

    python -B analyze_runA.py [runA_out_dir] [stored_dir] [results_md]
Reads out/runA/joint_s<seed>_tau2_rA{0,5,20,rd}.json, compares the rA0 runs with the stored tau = 2 runs (P-A1), and
writes RUN-A-RESULTS.md plus runA_summary.json beside the runs. Intervals: 95% percentile bootstrap over seeds,
2,000 resamples, rng seed 0; contrasts paired by seed. Verdict rules are the ones declared in the PREREG.
"""
import os, sys, json, glob, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out", "runA")
STORED = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "out")
MD = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "RUN-A-RESULTS.md")
X = V = 10.0
NB = 2000
CID = (0, 50, 100, 150, 200, 300)
R3N = {0: "off", 1: "TS-all", 2: "SUB-200"}
BUCK = ("0", "1-4", "5-19", "20-99", "100-499", "500+")


def subset_eq(ref, new):
    """Every key of the stored run (recursively for dicts) is present and identical in the new run."""
    if isinstance(ref, dict):
        return isinstance(new, dict) and all(k in new and subset_eq(v, new[k]) for k, v in ref.items() if k != "seconds")
    if isinstance(ref, list) and ref and isinstance(ref[0], dict):
        return isinstance(new, list) and len(new) == len(ref) and all(subset_eq(a, b) for a, b in zip(ref, new))
    return ref == new


def stored_runs(seed):
    out = []
    for suf in ("", "_ext", "_rec"):
        p = os.path.join(STORED, f"joint_s{seed:02d}_tau2{suf}.json")
        if os.path.exists(p):
            for r in json.load(open(p))["runs"]:
                if (r["r1"] == 0 and r["ring"] and r.get("att", "ring") == "ring" and r.get("target", 3) == 3
                        and r.get("ranker", "standing") == "standing" and abs(r.get("theta", 0.05) - 0.05) < 1e-9):
                    out.append((suf or "main", r))
    return out


def metrics(r):
    nk = float(np.sum(r["n_k"])); fr = float(np.sum(r["ring_k"])); ri = r["ring_info"]
    pers = float(ri["persons"]); s = fr / pers
    wh = V * np.asarray(r["new_sel"], float)
    fs = r["new_first_sel"]
    wn = np.asarray(r["wh_n"], float).sum(0); wd = np.asarray(r["wh_deals"], float).sum(0)
    Wh = np.where(wn > 0, V * wd / np.maximum(wn, 1), np.nan)
    return dict(ring_share=fr / nk, quality=float(np.sum(r["p_k"])) / nk, entry40=float(np.mean([f is not None and f <= 40 for f in fs])),
                frauds=fr, persons=pers, s=s, xs=X * s, wh=wh, wh_mean=float(wh.mean()), wh_median=float(np.median(wh)),
                sep=float(np.mean(wh > X * s)), cid={c: float(np.mean(wh >= c)) for c in CID}, Wh=Wh, Wn=wn,
                new_share=float(np.sum(r["new_k"])) / nk, ret_frac=float(np.sum(r["new_ret_bin"])) / max(float(np.sum(r["new_deals_bin"])), 1.0))


MDE_ROWS = []


def mde(name, d):
    """Record SD of paired differences and MDE = 2.8 SD / sqrt(n) (20 seeds: 0.63 SD)."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) > 1:
        sd = float(d.std(ddof=1)); MDE_ROWS.append((name, len(d), sd, 2.8 * sd / np.sqrt(len(d))))


def boot(x, rng):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    bs = x[rng.integers(0, len(x), size=(NB, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_ratio(a, b, rng):
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a)
    idx = rng.integers(0, n, size=(NB, n))
    v = a[idx].sum(1) / b[idx].sum(1)
    return [float(a.sum() / b.sum()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def f(b, pct=False, d=False, nd=1):
    if not np.isfinite(b[0]):
        return "n/a"
    if pct:
        return (f"{100*b[0]:+.{nd}f} [{100*b[1]:+.{nd}f}, {100*b[2]:+.{nd}f}] pp" if d else f"{100*b[0]:.{nd}f}% [{100*b[1]:.{nd}f}, {100*b[2]:.{nd}f}]")
    if abs(b[0]) >= 100:
        return (f"{b[0]:+,.0f} [{b[1]:+,.0f}, {b[2]:+,.0f}]" if d else f"{b[0]:,.0f} [{b[1]:,.0f}, {b[2]:,.0f}]")
    return (f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]" if d else f"{b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]")


def main():
    rng = np.random.default_rng(0)
    data = {}       # (cset, r2, r3) -> {seed: metrics}
    raw0 = {}       # (r2, r3) -> {seed: run} for the regression
    for p in sorted(glob.glob(os.path.join(RUN, "joint_s*_tau2_rA*.json"))):
        if "_smoke" in p:
            continue
        d = json.load(open(p)); cs = d["cset"]
        for r in d["runs"]:
            data.setdefault((cs, r["r2"], r["r3"]), {})[d["seed"]] = metrics(r)
            if cs == "rA0":
                raw0.setdefault((r["r2"], r["r3"]), {})[d["seed"]] = r
    md = ["# RUN A RESULTS: repeat-deal feedback, repeat-deal standing, honest deal stream (SIMULATED)\n",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `repo/joint/analyze_runA.py` from `repo/joint/out/runA/`. "
          "All numbers are SIMULATED: forest world = simulation seeded by real data (aggregates only). tau = 2, R1 off, "
          "hub ring to rank 3, theta = 0.05, p = 0.1, H = 200 rounds, v = x = 10 price units. Mean [95% percentile "
          "bootstrap over seeds, 2,000 resamples], contrasts paired by seed. Specification: PREREG-2026-12-04.md, Run A, "
          "worker specification of 2026-12-04.\n",
          "Scope: PLAN changes 1, 2, 3. **Change 5 (person-bound / expiring arrival label, P-A2, P-A3) moved to the "
          "separate run (track 33) and is not run here.**\n"]
    J = {}

    # ---------------- P-A1 regression ----------------
    n_ok = n_tot = 0; bad = []
    for (r2, r3), byseed in raw0.items():
        for sd, r in byseed.items():
            for src, ref in stored_runs(sd):
                if ref["r2"] == r2 and ref["r3"] == r3:
                    n_tot += 1
                    if subset_eq(ref, r):
                        n_ok += 1
                    else:
                        bad.append((sd, r2, r3, src))
    v1 = "held" if n_tot > 0 and n_ok == n_tot else ("failed" if n_tot else "not run")
    J["P-A1"] = dict(identical=n_ok, compared=n_tot, mismatches=bad[:20], verdict=v1)
    md.append("## P-A1. r = 0 reproduces every stored cell\n")
    md.append("| compared (stored run vs rA0 re-run, every stored key incl. per-round series) | identical | verdict |\n|---|---|---|")
    md.append(f"| {n_tot} | {n_ok} | **{v1}** |\n")
    if bad:
        md.append(f"Mismatches (seed, R2, R3, stored file): {bad[:20]}\n")

    seeds_of = lambda key: set(data.get(key, {}))
    def view(key, y, seeds):
        return np.array([data[key][s][y] for s in seeds], float)

    # ---------------- S_bar and W_H ----------------
    md.append("## Outcome: S_bar = frauds per identity used, by selection rule and feedback window r\n")
    md.append("Ratio of totals over seeds (ring frauds in k / ring identities used).\n")
    md.append("| R2 | R3 | r = 0 | r = 5 | r = 20 | x S_bar at r = 0 |\n|---|---|---|---|---|---|")
    for r2 in (0, 1):
        for r3 in (0, 1, 2):
            row = []
            for cs in ("rA0", "rA5", "rA20"):
                k = (cs, r2, r3); ss = sorted(seeds_of(k))
                if not ss:
                    row.append("not run"); continue
                b = boot_ratio(view(k, "frauds", ss), view(k, "persons", ss), rng)
                J[f"S_bar {cs} R2={r2} R3={R3N[r3]}"] = b; row.append(f3(b))
            k = ("rA0", r2, r3); ss = sorted(seeds_of(k))
            xs = boot_ratio(X * view(k, "frauds", ss), view(k, "persons", ss), rng) if ss else [np.nan] * 3
            md.append(f"| {r2} | {R3N[r3]} | " + " | ".join(row) + f" | {f(xs)} |")
    md.append("")

    md.append("## P-A4. Separating interval: honest newcomers with W_H > x S_bar\n")
    md.append("W_H = v x deals routed to an honest newcomer over 200 rounds; x S_bar from the same run (per seed). "
              "Share = per-seed share of the 10 newcomers, averaged over seeds.\n")
    md.append("| R2 | R3 | r | mean W_H | median W_H (mean over seeds) | x S_bar (per-seed mean) | share W_H > x S_bar | seeds |\n|---|---|---|---|---|---|---|---|")
    for r2 in (1, 0):
        for r3 in (1, 2):
            for cs in ("rA0", "rA5", "rA20"):
                k = (cs, r2, r3); ss = sorted(seeds_of(k))
                if not ss:
                    continue
                bm = boot(view(k, "wh_mean", ss), rng); bmed = boot(view(k, "wh_median", ss), rng)
                bx = boot(view(k, "xs", ss), rng); bs = boot(view(k, "sep", ss), rng)
                J[f"sep {cs} R2={r2} R3={R3N[r3]}"] = dict(wh=bm, xs=bx, share=bs)
                md.append(f"| {r2} | {R3N[r3]} | {cs[2:]} | {f(bm)} | {f(bmed)} | {f(bx)} | {f(bs, pct=True)} | {len(ss)} |")
    md.append("")
    ksub = J.get("sep rA0 R2=1 R3=SUB-200")
    if ksub:
        lo, hi = ksub["share"][1], ksub["share"][2]
        v4 = "held" if lo > 0.5 else ("failed" if hi < 0.5 else "undetermined (interval contains 0.5)")
    else:
        v4 = "not run"
    J["P-A4"] = v4
    md.append(f"P-A4 (declared cell: R2 on, SUB-200, r = 0; held if the share's interval lies above 0.5, failed if below): **{v4}**.\n")

    md.append("## Outcome: share of honest newcomers with W_H >= c_id (r = 0)\n")
    md.append("| R2 | R3 | " + " | ".join(f"c_id = {c}" for c in CID) + " |\n|---|---|" + "---|" * len(CID))
    for r2 in (0, 1):
        for r3 in (0, 1, 2):
            k = ("rA0", r2, r3); ss = sorted(seeds_of(k))
            if not ss:
                continue
            cells = []
            for c in CID:
                b = boot([data[k][s]["cid"][c] for s in ss], rng); J[f"cid R2={r2} R3={R3N[r3]} c={c}"] = b
                cells.append(f(b, pct=True, nd=0))
            md.append(f"| {r2} | {R3N[r3]} | " + " | ".join(cells) + " |")
    md.append("")

    # ---------------- W(h) and P-A5 ----------------
    md.append("## P-A5. W(h) by record bucket (v x deals in k per provider per 20-round bin, honest providers in k)\n")
    md.append("Record h = repeat deals with independent counterparties in k at the bin's start. Mean over seeds of the "
              "per-seed ratio of sums; a seed without providers in a bucket is dropped for that bucket. Monotone check: "
              "paired adjacent differences W(b+1) - W(b) over seeds having both buckets.\n")
    md.append("| ranker | R2 | R3 | " + " | ".join(f"h {b}" for b in BUCK) + " | adjacent differences with interval below 0 |\n|---|---|---|" + "---|" * (len(BUCK) + 1))
    v5_cells = []
    for cs, nm in (("rArd", "repeat-deal"), ("rA0", "standing")):
        for r2 in (0, 1):
            for r3 in (0, 1, 2):
                k = (cs, r2, r3); ss = sorted(seeds_of(k))
                if not ss:
                    continue
                Wh = np.vstack([data[k][s]["Wh"] for s in ss])
                cells = [f(boot(Wh[:, j], rng)) + f" (n={int(np.isfinite(Wh[:, j]).sum())})" for j in range(len(BUCK))]
                neg = []
                for j in range(len(BUCK) - 1):
                    dlt = Wh[:, j + 1] - Wh[:, j]; dlt = dlt[np.isfinite(dlt)]
                    if len(dlt) >= 5:
                        b = boot(dlt, rng)
                        if b[2] < 0:
                            neg.append(f"{BUCK[j]}->{BUCK[j+1]}: {f(b, d=True)}")
                if cs == "rArd":
                    v5_cells.append(len(neg) == 0)
                J[f"Wh {cs} R2={r2} R3={R3N[r3]}"] = dict(Wh_mean=np.nanmean(Wh, 0).tolist(), neg=neg)
                md.append(f"| {nm} | {r2} | {R3N[r3]} | " + " | ".join(cells) + f" | {'; '.join(neg) if neg else 'none'} |")
    md.append("")
    v5 = ("held" if all(v5_cells) else "failed") if v5_cells else "not run"
    J["P-A5"] = v5
    md.append(f"P-A5 (W(h) nondecreasing under repeat-deal standing; held if no adjacent difference has an interval "
              f"entirely below 0 in any of the repeat-deal cells run): **{v5}** ({sum(v5_cells)}/{len(v5_cells)} cells monotone).\n")

    # ---------------- mechanism row: repeat-deal standing vs standing ----------------
    md.append("## Mechanism row: repeat-deal-seeded standing vs standing (r = 0, paired)\n")
    ys = (("ring_share", True), ("entry40", True), ("quality", False))
    md.append("| R2 | R3 | ring share, rd | minus standing | newcomers within 40, rd | minus standing | mean success, rd | minus standing |\n|---|---|---|---|---|---|---|---|")
    for r2 in (0, 1):
        for r3 in (0, 1, 2):
            a, b_ = ("rArd", r2, r3), ("rA0", r2, r3)
            ss = sorted(seeds_of(a) & seeds_of(b_))
            if not ss:
                continue
            cells = []
            for y, pct in ys:
                lev = boot(view(a, y, ss), rng); dd = boot(view(a, y, ss) - view(b_, y, ss), rng)
                mde(f"rd minus standing, {y}, R2={r2} R3={R3N[r3]}", view(a, y, ss) - view(b_, y, ss))
                J[f"rd {y} R2={r2} R3={R3N[r3]}"] = dict(level=lev, diff=dd)
                cells += [f(lev, pct=pct), f(dd, pct=pct, d=True)]
            md.append(f"| {r2} | {R3N[r3]} | " + " | ".join(cells) + " |")
    md.append("")

    # ---------------- effect of the feedback window ----------------
    md.append("## Effect of the feedback window r (paired against r = 0)\n")
    md.append("| R2 | R3 | r | ring share | minus r = 0 | newcomers within 40, minus r = 0 | mean success, minus r = 0 |\n|---|---|---|---|---|---|---|")
    for r2 in (0, 1):
        for r3 in (0, 1, 2):
            for cs in ("rA5", "rA20"):
                a, b_ = (cs, r2, r3), ("rA0", r2, r3)
                ss = sorted(seeds_of(a) & seeds_of(b_))
                if not ss:
                    continue
                lev = boot(view(a, "ring_share", ss), rng)
                ds = [boot(view(a, y, ss) - view(b_, y, ss), rng) for y in ("ring_share", "entry40", "quality")]
                for y in ("ring_share", "entry40", "quality"):
                    mde(f"r={cs[2:]} minus r=0, {y}, R2={r2} R3={R3N[r3]}", view(a, y, ss) - view(b_, y, ss))
                J[f"window {cs} R2={r2} R3={R3N[r3]}"] = dict(level=lev, diffs=ds)
                md.append(f"| {r2} | {R3N[r3]} | {cs[2:]} | {f(lev, pct=True)} | {f(ds[0], pct=True, d=True)} | {f(ds[1], pct=True, d=True)} | {f(ds[2], d=True)} |")
    md.append("\nI23 on ring share by window r (R2 x R3 interaction, R3 level vs off):\n")
    md.append("| r | I23 TS-all | I23 SUB-200 |\n|---|---|---|")
    for cs in ("rA0", "rA5", "rA20"):
        row = []
        for r3 in (1, 2):
            ks = [(cs, 1, r3), (cs, 1, 0), (cs, 0, r3), (cs, 0, 0)]
            ss = sorted(set.intersection(*[seeds_of(k) for k in ks])) if all(seeds_of(k) for k in ks) else []
            if not ss:
                row.append("not run"); continue
            v_ = view(ks[0], "ring_share", ss) - view(ks[1], "ring_share", ss) - view(ks[2], "ring_share", ss) + view(ks[3], "ring_share", ss)
            b = boot(v_, rng); J[f"I23 {cs} R3={R3N[r3]}"] = b; row.append(f(b, pct=True, d=True)); mde(f"I23 ring share r={cs[2:]} {R3N[r3]}", v_)
        md.append(f"| {cs[2:]} | " + " | ".join(row) + " |")
    md.append("")

    md.append("## MDE per paired contrast (2.8 x SD of paired differences / sqrt(n); shares in fractions)\n")
    md.append("| contrast | n | SD | MDE |\n|---|---|---|---|")
    for nm, n_, sd, m_ in MDE_ROWS:
        md.append(f"| {nm} | {n_} | {sd:.4g} | {m_:.4g} |")
    md.append("")

    # ---------------- verdict summary and what was not run ----------------
    md.append("## Predictions\n")
    md.append("| prediction | verdict |\n|---|---|")
    md.append(f"| P-A1 r = 0 reproduces every stored cell | {J['P-A1']['verdict']} ({n_ok}/{n_tot}) |")
    md.append("| P-A2 person-bound label removes most of I23 | not run here: change 5 moved to track 33 |")
    md.append("| P-A3 expiring label shrinks I23 monotonically in 1/n | not run here: change 5 moved to track 33 |")
    md.append(f"| P-A4 W_H > x S_bar for most honest newcomers under SUB at v = 10 | {J['P-A4']} |")
    md.append(f"| P-A5 W(h) nondecreasing in h under repeat-deal standing | {J['P-A5']} |")
    expected = {(cs, r2, r3) for cs in ("rA0", "rA5", "rA20", "rArd") for r2 in (0, 1) for r3 in (0, 1, 2)}
    missing = sorted(k for k in expected if len(seeds_of(k)) < 20)
    md.append("\nNot run or incomplete (cells with fewer than 20 seeds): " +
              (", ".join(f"{cs} R2={r2} R3={R3N[r3]} ({len(seeds_of((cs, r2, r3)))} seeds)" for cs, r2, r3 in missing) if missing else "none") + ".")
    md.append("Not in Run A: PLAN change 4 (adaptive ring, person-price sweep) and change 6 (bond); change 5 moved to track 33.\n")
    md.append("Limits: the ring cannot fake repeat deals in this harness (requesters are honest persons), so the repeat-deal "
              "row is against a ring that can only buy attack edges; the return is the success draw itself (P(return) = "
              "success probability), delayed by r, not an extra request; one world, one ring type, tau = 2 only.\n")
    json.dump(J, open(os.path.join(RUN, "runA_summary.json"), "w"), indent=1, default=float)
    open(MD, "w").write("\n".join(md))
    print("\n".join(md))


def f3(b):
    return f"{b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]"


if __name__ == "__main__":
    main()
