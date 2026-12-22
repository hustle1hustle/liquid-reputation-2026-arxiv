"""Paired run-level analysis of the joint design (JOINT-DESIGN.md §4 and §6). SIMULATED.

    python -B analyze_joint.py [out_dir]     -> out/summary_joint.json and out/tables_joint.md
Per seed and world, every condition shares the world, the warm-up, the newcomer cohort and the exogenous streams, so
contrasts are paired by seed. Intervals: 95% percentile bootstrap over seeds, 2,000 resamples, in original units.
"""
import os, sys, json, glob, re, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "out")
X, PRICE = 10.0, 100.0
NB = 2000
R3N = {0: "off", 1: "TS-all", 2: "SUB-200"}
PCT = ("entry", "entry40", "entry_succ", "disc20", "new_share", "ring_share", "unseeded")
MONEY = ("payoff_free", "payoff_priced", "loss", "spend", "pr_free", "pr_priced")

OUTCOMES = [  # key, label, family, primary
    ("entry", "newcomers served (selected at least once) within 200 rounds, share of 10", "honest entry", True),
    ("entry40", "newcomers served within 40 rounds, share of 10", "honest entry", False),
    ("entry_succ", "newcomers with a success within 200 rounds, share", "honest entry", False),
    ("disc20", "best newcomer reaches standing rank 20 within 200 rounds (0/1)", "honest entry", False),
    ("new_share", "newcomers' share of selections in k", "honest entry", False),
    ("ring_share", "returners' share of selections in k", "returner exposure", True),
    ("payoff_free", "returner net payoff over 200 rounds, persons free (price units)", "economic harm", True),
    ("payoff_priced", "returner net payoff, person price 100 under R2 (price units)", "economic harm", True),
    ("pr_free", "returner net payoff per round, persons free", "economic harm", False),
    ("pr_priced", "returner net payoff per round, person price 100 under R2", "economic harm", False),
    ("loss", "counterparty loss = 10 x frauds over 200 rounds (price units)", "economic harm", True),
    ("spend", "returner fact spend (price units)", "economic harm", False),
    ("persons", "returner identities used (persons under R2)", "economic harm", False),
    ("quality", "mean true success probability of selections in k", "quality/exclusion", True),
    ("regret", "capped-oracle regret in k per round (expected successes)", "quality/exclusion", True),
    ("quality_all", "mean true success probability, all intents", "quality/exclusion", False),
    ("hon_marked", "honest persons marked (distinct, applied theta)", "quality/exclusion", True),
    ("hon_marked_ae", "of which attack-edge holders", "quality/exclusion", False),
    ("new_marked", "honest newcomers marked", "quality/exclusion", False),
    ("unseeded", "share of honest providers in k with no seed", "quality/exclusion", False),
]


def per_run(r):
    n_k = np.sum(r["n_k"]); fs = r["new_first_sel"]; fsu = r["new_first_succ"]; H = r["H"]
    o = dict(entry=np.mean([f is not None for f in fs]), entry40=np.mean([f is not None and f <= 40 for f in fs]),
             entry_succ=np.mean([f is not None for f in fsu]),
             disc20=float(min(r["best_new_rank"]) <= 20), new_share=np.sum(r["new_k"]) / n_k,
             quality=np.sum(r["p_k"]) / n_k, quality_all=np.sum(r["p_all"]) / np.sum(r["n_all"]),
             regret=np.mean(np.asarray(r["vstar_k"]) - np.asarray(r["p_k"])), unseeded=r["unseeded_honest_share_k"])
    ri = r.get("ring_info")
    if ri is not None:
        fr = np.sum(r["ring_k"]); sp = np.sum(ri["spend"]); m = ri.get("m", 10)
        extra = max(ri["persons"] - m, 0)
        pf = X * fr - sp; pp = pf - (PRICE * extra if r["r2"] else 0.0)
        o.update(ring_share=fr / n_k, loss=X * fr, spend=sp, persons=ri["persons"], payoff_free=pf, payoff_priced=pp,
                 pr_free=pf / H, pr_priced=pp / H,
                 hon_marked=ri["honest_marked"], hon_marked_ae=ri.get("honest_marked_ae", np.nan),
                 new_marked=ri["newcomers_marked"], n_ae=ri.get("n_ae", np.nan),
                 rec=ri.get("rec_marked"), rec_ae=ri.get("rec_marked_ae"),
                 events=ri["events"], ring_k=np.asarray(r["ring_k"]), m=m, n_vol=ri.get("n_vol", np.nan))
    return o


def boot(x, rng):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    bs = x[rng.integers(0, len(x), size=(NB, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def _merge_metric(a, b, where):
    """Keep additional bookkeeping from fs and rec. Shared values must agree exactly."""
    if isinstance(a, dict) and isinstance(b, dict):
        merged = {**a, **b}
        for k in a.keys() & b.keys():
            merged[k] = _merge_metric(a[k], b[k], f"{where}.{k}")
        return merged
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [_merge_metric(x, y, f"{where}[{i}]") for i, (x, y) in enumerate(zip(a, b))]
    if not np.array_equal(a, b, equal_nan=True):
        raise ValueError(f"Conflicting joint results for {where}")
    return a


def _series_digests(r):
    """Check time order even when totals agree, retaining one digest per series."""
    series = {k: v for k, v in r.items() if isinstance(v, list)}
    if r.get("ring_info") is not None:
        series["ring_info.spend"] = r["ring_info"]["spend"]
    return {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).digest() for k, v in series.items()}


def _baseline(record, cset, tau):
    return (record.get("cset", cset) == cset and record.get("tau", tau) == tau
            and record.get("H", 200) == 200 and record.get("rdelay", 0) == 0
            and record.get("ranker", "standing") in ("standing", "tr")
            and record.get("prior") is None and record.get("s_sub") is None)


def load(world, tau):
    """Baseline conditions by seed. Legacy aggregates can omit cset and rdelay."""
    data, sources, series = {}, {}, {}
    allowed = ("synth",) if world == "synth" else ("main", "ext", "fs", "rec")
    for p in sorted(glob.glob(os.path.join(OUT, f"joint_s*_tau{tau}*.json"))):
        name = os.path.basename(p)
        match = re.fullmatch(rf"joint_s[0-9]+_tau{tau}(?:_(.+))?\.json", name)
        if not match:
            continue
        cset = match[1] or "main"
        if cset not in allowed:
            continue
        with open(p) as f:
            d = json.load(f)
        if not _baseline(d, cset, tau):
            continue
        seed = d["seed"]
        for r in d["runs"]:
            if not _baseline(r, cset, tau):
                continue
            att = r.get("att", "ring") if r["ring"] else "none"
            key = (r.get("ranker", "standing"), r["r1"], r["r2"], r["r3"], att, r.get("target", 3), round(r.get("theta", 0.05), 3))
            row = per_run(r)
            rows = data.setdefault(key, {})
            files = sources.setdefault((key, seed), [])
            files.append(name)
            previous = series.setdefault((key, seed), {})
            current = _series_digests(r)
            if seed in rows:
                old = rows[seed]
                where = f"seed={seed}, condition={key}, files={', '.join(files)}"
                for k, digest in current.items():
                    if k in previous and previous[k] != digest:
                        raise ValueError(f"Conflicting joint results for {where}, series={k}")
                if old.keys() != row.keys():
                    raise ValueError(f"Conflicting joint metric sets for {where}")
                for k, v in old.items():
                    if k in ("rec", "rec_ae") and (v is None or row[k] is None):
                        row[k] = v if row[k] is None else row[k]
                    elif k in ("hon_marked_ae", "n_ae", "n_vol") and (np.isnan(v) or np.isnan(row[k])):
                        row[k] = v if np.isnan(row[k]) else row[k]
                    else:
                        row[k] = _merge_metric(v, row[k], f"{where}, metric={k}")
            previous.update(current)
            rows[seed] = row
    return data


def K_(ranker="standing", r1=0, r2=0, r3=0, att="ring", target=3, theta=0.05):
    return (ranker, r1, r2, r3, att, target, round(theta, 3))


class View:
    def __init__(self, data):
        self.data = data
        self.seeds = sorted(set.intersection(*[set(v) for v in data.values()])) if data else []

    def has(self, key):
        return key in self.data and set(self.seeds) <= set(self.data[key])

    def get(self, key, y):
        return np.array([self.data[key][s].get(y, np.nan) for s in self.seeds], float)


def fmt_d(m, lo, hi, y):
    if y in PCT:
        return f"{100*m:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] pp"
    if y in MONEY or abs(m) >= 100:
        return f"{m:+,.0f} [{lo:+,.0f}, {hi:+,.0f}]"
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def fmt_l(m, lo, hi, y):
    if y in PCT:
        return f"{100*m:.1f}% [{100*lo:.1f}, {100*hi:.1f}]"
    if y in MONEY or abs(m) >= 100:
        return f"{m:,.0f} [{lo:,.0f}, {hi:,.0f}]"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


def sign_word(lo, hi):
    return "positive" if lo > 0 else ("negative" if hi < 0 else "sign undetermined at this precision")


def section_cells(V, keys, cols, rng, md, title):
    md.append(f"#### {title}\n")
    md.append("| condition | " + " | ".join(cols) + " |\n" + "|---" * (len(cols) + 1) + "|")
    out = {}
    for nm, key in keys:
        if not V.has(key):
            continue
        row = {y: boot(V.get(key, y), rng) for y in cols}
        out[nm] = row
        md.append(f"| {nm} | " + " | ".join(fmt_l(*row[y], y) if np.isfinite(row[y][0]) else "n/a" for y in cols) + " |")
    md.append("")
    return out


def section_contrasts(V, specs, ys, rng, md, title):
    """specs: list of (name, [(+1/-1, key), ...])."""
    md.append(f"#### {title}\n")
    out = {}
    for y in ys:
        md.append(f"**{dict((o[0], o[1]) for o in OUTCOMES)[y]}**\n\n| contrast | mean [95% CI] | reading | seeds +/-/0 |\n|---|---|---|---|")
        for nm, terms in specs:
            if not all(V.has(k) for _, k in terms):
                continue
            v = sum(sg * V.get(k, y) for sg, k in terms)
            if np.isnan(v).all():
                continue
            b = boot(v, rng); out.setdefault(y, {})[nm] = dict(ci=b, signs=[int((v > 0).sum()), int((v < 0).sum()), int((v == 0).sum())])
            md.append(f"| {nm} | {fmt_d(*b, y)} | {sign_word(b[1], b[2]) if b[1] != b[2] else ('zero in every seed' if b[0] == 0 else 'same in every seed')} | "
                      f"{(v > 0).sum()}/{(v < 0).sum()}/{(v == 0).sum()} |")
        md.append("")
    return out


def eff(a, b):
    return [(+1, a), (-1, b)]


def inter(a1, a0, b1, b0):
    return [(+1, a1), (-1, a0), (-1, b1), (+1, b0)]


def forest_tau(tau, md, summ):
    V = View(load("forest", tau))
    if not V.data:
        return
    # restrict the paired seed set to the cells of the main 2^3
    main = [K_(r1=a, r2=b, r3=c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if K_(r1=a, r2=b, r3=c) in V.data]
    V.seeds = sorted(set.intersection(*[set(V.data[k]) for k in main]))
    rng = np.random.default_rng(0)
    S = summ.setdefault(f"forest tau={tau}", dict(seeds=V.seeds))
    md.append(f"## Forest world (simulation seeded by real data), tau = {tau}, {len(V.seeds)} paired seeds\n")
    cols = ["entry", "entry40", "disc20", "new_share", "ring_share", "payoff_free", "payoff_priced", "loss", "quality", "regret", "hon_marked"]
    keys = [(f"R1={a} R2={b} R3={R3N[c]}", K_(r1=a, r2=b, r3=c)) for a in (0, 1) for b in (0, 1) for c in (0, 1, 2)]
    keys += [(f"no ring, R3={R3N[c]}", K_(att="none", r3=c)) for c in (0, 1, 2)]
    S["cells_main"] = section_cells(V, keys, cols, rng, md, "Cells, standing ranker, hub ring to rank 3, theta = 0.05 (mean [95% CI over seeds])")
    specs = []
    for c in (1, 2):
        n = R3N[c]
        for a in (0, 1):
            for b in (0, 1):
                specs.append((f"R3 {n} effect at R1={a}, R2={b}", eff(K_(r1=a, r2=b, r3=c), K_(r1=a, r2=b))))
        for b in (0, 1):
            specs.append((f"I13 [{n}] at R2={b}", inter(K_(r1=1, r2=b, r3=c), K_(r1=1, r2=b), K_(r1=0, r2=b, r3=c), K_(r1=0, r2=b))))
        for a in (0, 1):
            specs.append((f"I23 [{n}] at R1={a}", inter(K_(r1=a, r2=1, r3=c), K_(r1=a, r2=1), K_(r1=a, r2=0, r3=c), K_(r1=a, r2=0))))
    specs += [("R1 main (R2 off, R3 off)", eff(K_(r1=1), K_())), ("R2 main (R1 off, R3 off)", eff(K_(r2=1), K_()))]
    for c in (0, 1, 2):
        specs.append((f"ring present minus absent, R3={R3N[c]}", eff(K_(r3=c), K_(att="none", r3=c))))
    ys = ["entry", "entry40", "disc20", "new_share", "ring_share", "payoff_free", "payoff_priced", "pr_priced", "loss", "quality", "regret", "hon_marked"]
    S["contrasts_main"] = section_contrasts(V, specs, ys, rng, md, "Paired contrasts (difference in original units; pp = percentage points)")

    # returner variants at R1 off
    for att, tg, lab in (("zero", 3, "zero-spend returner"), ("evasion", 3, "threshold-evasion ring"), ("ring", 20, "hub ring to rank 20")):
        ks = [(f"{lab}, R2={b}, R3={R3N[c]}", K_(att=att, target=tg, r2=b, r3=c)) for b in (0, 1) for c in (0, 1, 2)]
        if not any(V.has(k) for _, k in ks):
            continue
        S[f"cells_{att}{tg}"] = section_cells(V, ks, ["entry40", "new_share", "ring_share", "payoff_free", "payoff_priced", "pr_priced", "loss", "quality", "hon_marked"], rng, md,
                                             f"Returner variant: {lab} (R1 off)")
        sp = []
        for c in (1, 2):
            for b in (0, 1):
                sp.append((f"R3 {R3N[c]} effect at R2={b}", eff(K_(att=att, target=tg, r2=b, r3=c), K_(att=att, target=tg, r2=b))))
            sp.append((f"I23 [{R3N[c]}]", inter(K_(att=att, target=tg, r2=1, r3=c), K_(att=att, target=tg, r2=1), K_(att=att, target=tg, r3=c), K_(att=att, target=tg))))
        for c in (0, 1, 2):
            sp.append((f"R2 effect at R3={R3N[c]}", eff(K_(att=att, target=tg, r2=1, r3=c), K_(att=att, target=tg, r3=c))))
        S[f"contrasts_{att}{tg}"] = section_contrasts(V, sp, ["ring_share", "payoff_free", "payoff_priced", "loss", "entry40", "quality"], rng, md, f"Contrasts: {lab}")

    # best-of menu (R1 off): no entry, ring rank 3, ring rank 20, zero-spend, evasion
    menu = {"ring rank 3": ("ring", 3), "ring rank 20": ("ring", 20), "zero-spend": ("zero", 3), "evasion": ("evasion", 3)}
    md.append("#### Best-of menu (R1 off): maximum of estimated mean payoffs over {no entry, ring to rank 3, ring to rank 20, zero-spend, evasion}\n")
    md.append("Maximum over noisy means of a finite, fixed menu: an optimistic, selected statistic (not held out). "
              "The interval is the seed-paired interval of the selected plan's payoff.\n")
    md.append("| cell | payoff | plans available | best plan | its mean [95% CI] | mean of per-seed max (foresight) |\n|---|---|---|---|---|---|")
    S["menu"] = {}
    for b in (0, 1):
        for c in (0, 1, 2):
            for y in ("payoff_free", "payoff_priced"):
                if y == "payoff_priced" and b == 0:
                    continue
                avail = {nm: K_(att=a, target=t, r2=b, r3=c) for nm, (a, t) in menu.items() if V.has(K_(att=a, target=t, r2=b, r3=c))}
                if not avail:
                    continue
                means = {nm: float(np.mean(V.get(k, y))) for nm, k in avail.items()}
                best = max(means, key=means.get)
                if means[best] <= 0:
                    sel = "no entry"; ci = [0.0, 0.0, 0.0]
                else:
                    sel = best; ci = boot(V.get(avail[best], y), rng)
                pmax = np.max(np.vstack([np.zeros(len(V.seeds))] + [V.get(k, y) for k in avail.values()]), 0).mean()
                S["menu"][f"R2={b} R3={R3N[c]} {y}"] = dict(best=sel, ci=ci, means=means, foresight=float(pmax))
                md.append(f"| R2={b}, R3={R3N[c]} | {'free' if y == 'payoff_free' else 'person 100'} | {', '.join(avail)} | {sel} | "
                          f"{fmt_l(*ci, y)} | {pmax:,.0f} |")
    md.append("")

    # applied theta and recorded collateral
    md.append("#### The mark M_theta: honest persons marked (R1 off, R2 on, hub ring to rank 3)\n")
    md.append("Applied: the threshold in force. Recorded: at every marking event of the theta = 0.05 runs, the honest persons "
              "each threshold would have marked (distinct per run). AE share = share of the ring's honest attack-edge sources "
              "among them.\n")
    md.append("| R3 | applied theta | honest marked (applied) | of which AE holders | AE holders in run | returner share | payoff (free) | loss |\n|---|---|---|---|---|---|---|---|")
    S["theta"] = {}
    for c in (0, 1, 2):
        for th in (0.01, 0.05, 0.10):
            k = K_(r2=1, r3=c, theta=th)
            if not V.has(k):
                continue
            row = {y: boot(V.get(k, y), rng) for y in ("hon_marked", "hon_marked_ae", "n_ae", "ring_share", "payoff_free", "loss")}
            S["theta"][f"R3={R3N[c]} theta={th}"] = row
            md.append(f"| {R3N[c]} | {th} | " + " | ".join(fmt_l(*row[y], y) for y in ("hon_marked", "hon_marked_ae", "n_ae", "ring_share", "payoff_free", "loss")) + " |")
    md.append("\n| R3 | recorded at | honest persons (distinct per run) | AE holders among them | share of all AE holders | events | honest per event |\n|---|---|---|---|---|---|---|")
    for c in (0, 1, 2):
        k = K_(r2=1, r3=c)
        if not V.has(k):
            continue
        runs = [V.data[k][s] for s in V.seeds]
        if any(r.get("rec") is None for r in runs):
            continue
        ev = [e for r in runs for e in r["events"]]
        for th in ("0.01", "0.05", "0.1"):
            hm = [r["rec"][th] for r in runs]; ae = [r["rec_ae"][th] for r in runs]; nae = [r["n_ae"] for r in runs]
            md.append(f"| {R3N[c]} | {th} | {fmt_l(*boot(hm, rng), 'x')} | {fmt_l(*boot(ae, rng), 'x')} | "
                      f"{100 * np.sum(ae) / max(np.sum(nae), 1):.2f}% | {len(ev)} | {np.mean([e['honest_ge'][th] for e in ev]) if ev else 0:.3f} |")
    md.append("")

    # TrustRank R1
    ks = [(f"TrustRank tau_open={2 if a else 1} (R1={a}), R3={R3N[c]}", K_(ranker="tr", r1=a, r3=c)) for a in (0, 1) for c in (0, 1, 2)]
    if any(V.has(k) for _, k in ks):
        S["cells_tr"] = section_cells(V, ks, ["entry40", "disc20", "new_share", "ring_share", "payoff_free", "loss", "quality", "regret", "unseeded"], rng, md,
                                      "R1 as TrustRank seed admission (R2 off, hub ring to rank 3)")
        sp = [(f"R1 effect at R3={R3N[c]}", eff(K_(ranker="tr", r1=1, r3=c), K_(ranker="tr", r3=c))) for c in (0, 1, 2)]
        sp += [(f"I13 [{R3N[c]}] (TrustRank)", inter(K_(ranker="tr", r1=1, r3=c), K_(ranker="tr", r1=1), K_(ranker="tr", r3=c), K_(ranker="tr"))) for c in (1, 2)]
        S["contrasts_tr"] = section_contrasts(V, sp, ["entry40", "disc20", "ring_share", "payoff_free", "loss", "quality"], rng, md, "Contrasts: TrustRank R1 x R3")

    # trajectories
    md.append("#### Trajectories: returner selections in k per 20-round bin (mean over seeds); seeds with more frauds in rounds 101-200 than 1-100\n")
    md.append("| cell | per 20 rounds | growing seeds |\n|---|---|---|")
    S["traj"] = {}
    for b in (0, 1):
        for c in (0, 1, 2):
            for att, tg in (("ring", 3), ("zero", 3), ("evasion", 3)):
                k = K_(att=att, target=tg, r2=b, r3=c)
                if not V.has(k):
                    continue
                rk = np.vstack([V.data[k][s]["ring_k"] for s in V.seeds]); H = rk.shape[1]
                bins = rk[:, :20 * (H // 20)].reshape(len(V.seeds), -1, 20).sum(2).mean(0)
                g = int((rk[:, H // 2:].sum(1) > rk[:, :H // 2].sum(1)).sum())
                S["traj"][f"{att} R2={b} R3={R3N[c]}"] = dict(bins=bins.round(1).tolist(), growing=g)
                md.append(f"| {att}, R2={b}, R3={R3N[c]} | {bins.round(0).astype(int).tolist()} | {g}/{len(V.seeds)} |")
    md.append("")


def synth(md, summ):
    V = View(load("synth", 2))
    if not V.data:
        return
    rng = np.random.default_rng(0)
    S = summ.setdefault("synthetic tau=2", dict(seeds=V.seeds))
    md.append(f"## Synthetic world (SYNTHETIC), tau = 2, R2 off, {len(V.seeds)} paired seeds\n")
    keys = [(f"R1={a} R3={R3N[c]}", K_(r1=a, r3=c)) for a in (0, 1) for c in (0, 1, 2)] + [(f"no ring, R3={R3N[c]}", K_(att="none", r3=c)) for c in (0, 1, 2)]
    S["cells"] = section_cells(V, keys, ["entry", "entry40", "disc20", "new_share", "ring_share", "payoff_free", "loss", "quality", "regret", "unseeded"], rng, md, "Cells")
    sp = [(f"R1 effect at R3={R3N[c]}", eff(K_(r1=1, r3=c), K_(r3=c))) for c in (0, 1, 2)]
    sp += [(f"R3 {R3N[c]} effect at R1={a}", eff(K_(r1=a, r3=c), K_(r1=a))) for c in (1, 2) for a in (0, 1)]
    sp += [(f"I13 [{R3N[c]}]", inter(K_(r1=1, r3=c), K_(r1=1), K_(r3=c), K_())) for c in (1, 2)]
    S["contrasts"] = section_contrasts(V, sp, ["entry", "entry40", "disc20", "new_share", "ring_share", "payoff_free", "loss", "quality", "regret"], rng, md, "Contrasts")


def main():
    summ = {}; md = ["# Joint R1 x R2 x R3: tables (SIMULATED)\n"]
    for tau in (2, 0, 10):
        forest_tau(tau, md, summ)
    synth(md, summ)
    json.dump(summ, open(os.path.join(OUT, "summary_joint.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "tables_joint.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
