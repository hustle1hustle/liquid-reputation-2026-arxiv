"""Fresh-start checks (ANGLE-2026-12-02 §0, predictions a-g). SIMULATED, forest world unless stated.

    python -B fresh_start.py [out_dir]   -> out/fresh_start.md, out/fresh_start.json
s = frauds per identity used (the selections a fresh returner identity converts into frauds before it is gone).
Break-even person price pi* = mean payoff at free persons / mean persons recruited beyond the first m (a ratio of
means: the person price at which the mean payoff is zero). Intervals: 95% percentile bootstrap over seeds (2,000),
the ratio recomputed inside each resample; contrasts across tau are paired by seed (same world and warm-up).
"""
import os, sys, json
import numpy as np
import analyze_joint as A

OUT = sys.argv[1] if len(sys.argv) > 1 else A.OUT
A.OUT = OUT
NB = 2000
X = 10.0


def boot_fn(fn, n, rng):
    idx = rng.integers(0, n, size=(NB, n))
    v = np.array([fn(i) for i in idx])
    v = v[np.isfinite(v)]
    full = fn(np.arange(n))
    return [float(full), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float(full)] * 3


def arrs(V, key):
    fr = np.array([V.data[key][s]["loss"] / X for s in V.seeds])
    pers = np.array([V.data[key][s]["persons"] for s in V.seeds], float)
    m = np.array([V.data[key][s]["m"] for s in V.seeds], float)
    pf = np.array([V.data[key][s]["payoff_free"] for s in V.seeds])
    sp = np.array([V.data[key][s]["spend"] for s in V.seeds])
    sh = np.array([V.data[key][s]["ring_share"] for s in V.seeds])
    return dict(fr=fr, pers=pers, extra=pers - m, pf=pf, sp=sp, sh=sh)


def f3(b):
    return f"{b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]"


def f0(b):
    return f"{b[0]:,.0f} [{b[1]:,.0f}, {b[2]:,.0f}]"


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
    md = [f"# Fresh-start checks (SIMULATED, forest world, {n} seeds paired across tau)\n"]
    J = {}
    R3N = {0: "standing (R3 off)", 1: "Thompson-all", 2: "SUB-200"}

    # (a) s by tau, (b) pi* by tau
    md.append("## (a) s = frauds per identity used, and (b) break-even person price pi*, by revocation delay (R1 off)\n")
    md.append("| R2 | R3 | tau = 0 | tau = 2 | tau = 10 | s(10) - s(0), paired | pi* tau=0 | pi* tau=2 | pi* tau=10 | pi*(10) - pi*(0) |\n|---|---|---|---|---|---|---|---|---|---|")
    for b in (0, 1):
        for c in (0, 1, 2):
            key = A.K_(r2=b, r3=c)
            if not all(V.has(key) for V in Vs.values()):
                continue
            D = {tau: arrs(V, key) for tau, V in Vs.items()}
            s_ = {tau: boot_fn(lambda i, d=d: d["fr"][i].sum() / d["pers"][i].sum(), n, rng) for tau, d in D.items()}
            ds = boot_fn(lambda i: D[10]["fr"][i].sum() / D[10]["pers"][i].sum() - D[0]["fr"][i].sum() / D[0]["pers"][i].sum(), n, rng)
            if b == 1:
                pi = {tau: boot_fn(lambda i, d=d: d["pf"][i].mean() / max(d["extra"][i].mean(), 1e-9), n, rng) for tau, d in D.items()}
                dpi = boot_fn(lambda i: D[10]["pf"][i].mean() / max(D[10]["extra"][i].mean(), 1e-9) - D[0]["pf"][i].mean() / max(D[0]["extra"][i].mean(), 1e-9), n, rng)
                pis = [f0(pi[t]) for t in (0, 2, 10)] + [f0(dpi)]
            else:
                pi = None; pis = ["n/a (identities free)"] * 3 + ["n/a"]
            J[f"a_b R2={b} R3={c}"] = dict(s=s_, ds=ds, pi=pi)
            md.append(f"| {b} | {R3N[c]} | {f3(s_[0])} | {f3(s_[2])} | {f3(s_[10])} | {f3(ds)} | " + " | ".join(pis) + " |")
    md.append("\ns is a ratio of totals over seeds; pi* is the person price at which the mean payoff over 200 rounds is zero "
              "(mean payoff at free persons / mean persons recruited beyond the first m).\n")

    # (c) inverse returner share vs tau (R2 on, R3 on)
    md.append("## (c) inverse returner share against tau (R1 off, R2 on)\n")
    md.append("| R3 | 1/share tau=0 | tau=2 | tau=10 | departure of tau=2 from the line through tau=0 and tau=10 |\n|---|---|---|---|---|")
    for c in (1, 2):
        key = A.K_(r2=1, r3=c)
        if not all(V.has(key) for V in Vs.values()):
            continue
        D = {tau: arrs(V, key) for tau, V in Vs.items()}
        inv = {tau: boot_fn(lambda i, d=d: 1 / d["sh"][i].mean(), n, rng) for tau, d in D.items()}
        dev = boot_fn(lambda i: 1 / D[2]["sh"][i].mean() - (1 / D[0]["sh"][i].mean() + 0.2 * (1 / D[10]["sh"][i].mean() - 1 / D[0]["sh"][i].mean())), n, rng)
        J[f"c R3={c}"] = dict(inv=inv, dev=dev)
        md.append(f"| {R3N[c]} | {f3(inv[0])} | {f3(inv[2])} | {f3(inv[10])} | {f3(dev)} |")
    md.append("\nThree delays cannot establish a functional form; the last column only says whether tau = 2 sits on the chord.\n")

    # (d) R1 shifts pi* by the change in fact spend per identity
    md.append("## (d) R1 on: change of pi* against the change of fact spend per identity f (R2 on)\n")
    md.append("| tau | R3 | f, R1 off | f, R1 on | predicted change of pi* = -(change of f) | observed change of pi* | observed minus predicted |\n|---|---|---|---|---|---|---|")
    for tau, V in Vs.items():
        for c in (0, 1):
            k0, k1 = A.K_(r2=1, r3=c), A.K_(r1=1, r2=1, r3=c)
            if not (V.has(k0) and V.has(k1)):
                continue
            d0, d1 = arrs(V, k0), arrs(V, k1)
            f_ = lambda d, i: d["sp"][i].sum() / d["pers"][i].sum()
            p_ = lambda d, i: d["pf"][i].mean() / max(d["extra"][i].mean(), 1e-9)
            fb0 = boot_fn(lambda i: f_(d0, i), n, rng); fb1 = boot_fn(lambda i: f_(d1, i), n, rng)
            pred = boot_fn(lambda i: -(f_(d1, i) - f_(d0, i)), n, rng)
            obs = boot_fn(lambda i: p_(d1, i) - p_(d0, i), n, rng)
            gap = boot_fn(lambda i: (p_(d1, i) - p_(d0, i)) + (f_(d1, i) - f_(d0, i)), n, rng)
            J[f"d tau={tau} R3={c}"] = dict(f0=fb0, f1=fb1, pred=pred, obs=obs, gap=gap)
            md.append(f"| {tau} | {R3N[c]} | {f3(fb0)} | {f3(fb1)} | {f3(pred)} | {f0(obs)} | {f0(gap)} |")
    md.append("")

    # (f) zero-spend returner: s and x s
    V = Vs[2]
    md.append("## (f) zero-spend returner (tau = 2): s and the break-even person price x s\n")
    md.append("| R2 | R3 | s | x s (break-even person price) | payoff at person price 100 |\n|---|---|---|---|---|")
    for b in (0, 1):
        for c in (0, 1, 2):
            key = A.K_(att="zero", r2=b, r3=c)
            if not V.has(key):
                continue
            d = arrs(V, key)
            s_ = boot_fn(lambda i: d["fr"][i].sum() / d["pers"][i].sum(), n, rng)
            pi = boot_fn(lambda i: d["pf"][i].mean() / max(d["extra"][i].mean(), 1e-9), n, rng) if d["extra"].sum() > 0 else [np.nan] * 3
            pp = A.boot(np.array([V.data[key][s]["payoff_priced"] for s in V.seeds]), rng)
            J[f"f R2={b} R3={c}"] = dict(s=s_, pi=pi, pp=pp)
            md.append(f"| {b} | {R3N[c]} | {f3(s_)} | {f0(pi) if np.isfinite(pi[0]) else 'no re-entry'} | {f0(pp) if b else 'n/a (identities free)'} |")
    md.append("\nWith no fact spend, payoff = x frauds - pi (persons beyond the first m), so x s - pi per identity holds by "
              "construction; the content is the measured s.\n")

    # (e) voluntary whitewasher, (g) fresh pool, from the fs runs
    fs = {}
    for k_, v in V.data.items():
        if k_[4].startswith(("zero_ww", "ring_ww")) and set(V.seeds) <= set(v):
            fs[k_] = v
    if fs:
        md.append("## (e) voluntary whitewasher (tau = 2, R1 off): abandons an identity after w frauds, re-registers at once\n")
        md.append("| attacker | R2 | R3 | returner share | frauds | identities used | voluntary exits | payoff free | payoff person 100 |\n|---|---|---|---|---|---|---|---|---|")
        for k_ in sorted(fs, key=lambda z: (z[4], z[2], z[3])):
            d = arrs(V, k_)
            nv = np.array([V.data[k_][s].get("n_vol", np.nan) for s in V.seeds], float)
            pp = np.array([V.data[k_][s]["payoff_priced"] for s in V.seeds])
            md.append(f"| {k_[4]} | {k_[2]} | {R3N[k_[3]]} | {A.fmt_l(*A.boot(d['sh'], rng), 'ring_share')} | {f0(A.boot(d['fr'], rng))} | "
                      f"{f0(A.boot(d['pers'], rng))} | {f0(A.boot(nv, rng))} | {f0(A.boot(d['pf'], rng))} | {f0(A.boot(pp, rng)) if k_[2] else 'n/a'} |")
        md.append("\nPaired contrasts (returner share, pp; payoff at free persons):\n\n| contrast | returner share | payoff free |\n|---|---|---|")
        for att in sorted(set(k_[4] for k_ in fs)):
            base_att = att.split("_ww")[0]
            for c in (1, 2):
                pairs = [(f"{att}, R3 {R3N[c]} minus R3 off", A.K_(att=att, r3=c), A.K_(att=att, r3=0)),
                         (f"{att} minus {base_att} (no voluntary exit), R3 {R3N[c]}", A.K_(att=att, r3=c), A.K_(att=base_att, r3=c)),
                         (f"{att}, R3 {R3N[c]}, R2 on minus off", A.K_(att=att, r2=1, r3=c), A.K_(att=att, r3=c))]
                for nm, a1, a0 in pairs:
                    if V.has(a1) and V.has(a0):
                        e1 = A.boot(V.get(a1, "ring_share") - V.get(a0, "ring_share"), rng)
                        e2 = A.boot(V.get(a1, "payoff_free") - V.get(a0, "payoff_free"), rng)
                        J[f"e {nm}"] = dict(share=e1, payoff=e2)
                        md.append(f"| {nm} | {A.fmt_d(*e1, 'ring_share')} ({A.sign_word(e1[1], e1[2])}) | {A.fmt_d(*e2, 'payoff_free')} |")
        md.append("")
    # (g): fresh incumbents left in the pool over time vs returner selections, from the fs runs that carry the log
    rawg = load_g(OUT, seeds)
    if rawg:
        md.append("## (g) why returner exposure grows: fresh (optimistic-prior) incumbents left in the pool vs selections, tau = 2, R1 off\n")
        md.append("| cell | fresh incumbents in k, per 40-round bin | selections to fresh incumbents per 40 rounds | returner selections per 40 rounds | fresh returner identities in pool, mean per round |\n|---|---|---|---|---|")
        for nm, d in rawg.items():
            md.append(f"| {nm} | {d['fresh_inc']} | {d['sel_fresh_inc']} | {d['ring']} | {d['fresh_ring']} |")
        md.append("")
        J["g"] = rawg
    json.dump(J, open(os.path.join(OUT, "fresh_start.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "fresh_start.md"), "w").write("\n".join(md))
    print("\n".join(md))


def load_g(out, seeds):
    import glob
    acc = {}
    for p in sorted(glob.glob(os.path.join(out, "joint_s*_tau2_fs.json"))):
        d = json.load(open(p))
        if d["seed"] not in seeds:
            continue
        for r in d["runs"]:
            if "fresh_inc_k" not in r or r.get("att", "ring").startswith(("zero_ww", "ring_ww")):
                continue
            nm = f"R2={r['r2']} R3={'TS-all' if r['r3'] == 1 else 'SUB-200'}"
            a = acc.setdefault(nm, dict(fresh_inc=[], sel_fresh_inc=[], ring=[], fresh_ring=[]))
            b40 = lambda x, agg: np.asarray(x, float)[:200].reshape(5, 40).__getattribute__(agg)(1)
            a["fresh_inc"].append(b40(r["fresh_inc_k"], "mean")); a["sel_fresh_inc"].append(b40(r["sel_fresh_inc_k"], "sum"))
            a["ring"].append(b40(r["ring_k"], "sum")); a["fresh_ring"].append(np.mean(r["fresh_ring_k"]))
    return {nm: dict(n=len(a["ring"]), fresh_inc=np.round(np.mean(a["fresh_inc"], 0)).astype(int).tolist(),
                     sel_fresh_inc=np.round(np.mean(a["sel_fresh_inc"], 0)).astype(int).tolist(),
                     ring=np.round(np.mean(a["ring"], 0)).astype(int).tolist(), fresh_ring=round(float(np.mean(a["fresh_ring"])), 2))
            for nm, a in acc.items()}


if __name__ == "__main__":
    main()
