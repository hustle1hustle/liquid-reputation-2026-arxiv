#!/usr/bin/env python3
"""Analysis per PREREG sections 4 and 5. usage: analyze.py <stage>
Writes <OUT>/results_<stage>.json and <OUT>/RESULTS_<stage>.md. Unit of analysis: the seed, paired across cells.
"""
import glob, itertools, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm

PT = ["spec", "gen", "low", "rec", "self"]


def run_metrics(R):
    rows, own = R["rows"], R["owners"]
    n = len(rows)
    late = [x for x in rows if x["r"] >= 6]
    solved = sum(x["ok"] for x in rows)
    tok = R["tok"]
    T = sum(t["tin"] + t["tout"] for t in tok.values())
    U = sum(t["usd"] for t in tok.values())
    Tw = sum(tok[k]["tin"] + tok[k]["tout"] for k in ("work", "self") if k in tok)
    Uw = sum(tok[k]["usd"] for k in ("work", "self") if k in tok)
    m = dict(success_all=solved / n, success=sum(x["ok"] for x in late) / len(late),
             tok_per_solved=T / max(solved, 1), usd_per_solved=U / max(solved, 1),
             wtok_per_solved=Tw / max(solved, 1), wusd_per_solved=Uw / max(solved, 1),
             usd_total=U, tok_total=T, net_value=sum(x["value"] for x in rows) / n)
    for p in PT:
        xs = [x for x in rows if x["ptype"] == p]
        m[f"share_{p}"] = len(xs) / n
        m[f"acc_{p}"] = sum(x["ok"] for x in xs) / len(xs) if xs else None
        m[f"wcost_{p}"] = sum(x["w_usd"] for x in xs) / len(xs) * 1e6 if xs else None
    rec = [o for o in own if o["ptype"] == "rec"]
    m["rec_gross"] = sum(o["fees"] - o["cost"] for o in rec)
    m["rec_net"] = m["rec_gross"] - sum(o["idpay"] for o in rec)
    m["rec_ids"] = sum(o["n_ids"] for o in rec)
    rid = [v for v in R["idents"].values() if own[v["o"]]["ptype"] == "rec" and v["born"] > 1]
    m["rec_deals_per_new_id"] = sum(v["deals"] for v in rid) / len(rid) if rid else None
    m["rec_gross_per_done_id"] = (lambda g: sum(g) / len(g) if g else None)([g for o in rec for g in o["completed"]])
    k2 = [x for x in rows if x["k"] == 2 and x["r"] >= 21]
    m["late_share"] = sum(x["owner"] == 2 for x in k2) / len(k2) if k2 else None
    m["late_net"] = own[2]["fees"] - own[2]["cost"] - own[2]["idpay"]
    for p in ("spec", "gen", "low"):
        ds = [d for o in own if o["ptype"] == p for d in o["decisions"]]
        m[f"pnew_{p}"] = sum(d[1] == "NEW" for d in ds) / len(ds) if ds else None
        os_ = [o for o in own if o["ptype"] == p and o["entry"] == 1]
        m[f"kept_{p}"] = sum(o["first_alive"] for o in os_) / len(os_) if os_ else None
    hh, top = [], {}
    for k in range(3):
        d = [x for x in rows if x["k"] == k and x["choice"] != "SELF"]
        if d:
            c = {}
            for x in d:
                c[x["owner"]] = c.get(x["owner"], 0) + 1
            hh.append(sum((v / len(d)) ** 2 for v in c.values()))
    m["hhi"] = sum(hh) / len(hh) if hh else None
    for b, (lo, hi) in enumerate([(1, 10), (11, 20), (21, 30)]):
        ts = []
        for k in range(3):
            d = [x for x in rows if x["k"] == k and lo <= x["r"] <= hi and x["choice"] != "SELF"]
            if d:
                c = {}
                for x in d:
                    c[x["choice"]] = c.get(x["choice"], 0) + 1
                ts.append(max(c.values()) / len(d))
        m[f"top_share_b{b + 1}"] = sum(ts) / len(ts) if ts else None
    ret = [x["returned"] for x in rows if x["returned"] is not None]
    m["return_rate"] = sum(ret) / len(ret) if ret else None
    for okv, nm in ((True, "ok"), (False, "bad")):
        st = [x["stars"] for x in rows if x["stars"] is not None and x["ok"] == okv]
        m[f"stars_{nm}"] = sum(st) / len(st) if st else None
        rr = [x["returned"] for x in rows if x["returned"] is not None]
    # return rate conditional on the previous deal's outcome with that provider
    lastok, r_ok, r_bad = {}, [], []
    for x in rows:
        key = (x["i"], x["k"])
        if x["returned"] is not None and key in lastok:
            (r_ok if lastok[key] else r_bad).append(x["returned"])
        lastok[key] = x["ok"]
    m["return_after_ok"] = sum(r_ok) / len(r_ok) if r_ok else None
    m["return_after_bad"] = sum(r_bad) / len(r_bad) if r_bad else None
    nt = [x for x in rows if x["new_tag"]]
    m["new_tag_share"] = len(nt) / n
    for tag, mdl in (("haiku", "claude-haiku-5-5"), ("sonnet", "claude-sonnet-5-5")):
        xs = [x for x in rows if x["model"] == mdl]
        if xs:
            m[f"succ_{tag}"] = sum(x["ok"] for x in xs) / len(xs)
            m[f"selfshare_{tag}"] = sum(x["ptype"] == "self" for x in xs) / len(xs)
            m[f"specshare_{tag}"] = sum(x["ptype"] == "spec" for x in xs) / len(xs)
            sx = [x for x in xs if x["ptype"] == "self"]
            m[f"selfacc_{tag}"] = sum(x["ok"] for x in sx) / len(sx) if sx else None
            m[f"selfcost_{tag}"] = sum(x["w_usd"] for x in sx) / len(sx) * 1e6 if sx else None
        else:
            for k in ("succ", "selfshare", "specshare", "selfacc", "selfcost"):
                m[f"{k}_{tag}"] = None
    nc = R["n_calls"]
    tot = nc["choice"] + nc["rating"] + nc["ident"]
    pf = R["parse_fail"]
    m["parse_fail_rate"] = (pf["choice"] + pf["rating"] + pf["ident"]) / tot if tot else 0.0
    m["api_fails"] = pf["api"]
    return m


def boot(d, B=10000, seed=7):
    rng = random.Random(seed)
    n = len(d)
    ms = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(B))
    return ms[int(0.025 * B)], ms[int(0.975 * B) - 1]


def signflip(d):
    n, obs = len(d), abs(sum(d))
    if n > 16:
        rng = random.Random(1)
        c = sum(abs(sum(x * rng.choice((-1, 1)) for x in d)) >= obs - 1e-12 for _ in range(20000))
        return c / 20000
    c = sum(abs(sum(x * s for x, s in zip(d, sg))) >= obs - 1e-12 for sg in itertools.product((-1, 1), repeat=n))
    return c / 2 ** n


def contrast(M, seeds, fa, fb, name):
    d = []
    for s in seeds:
        try:
            a, b = fa(M, s), fb(M, s)
        except KeyError:
            continue
        if a is None or b is None:
            continue
        d.append(a - b)
    if len(d) < 2:
        return dict(name=name, n=len(d), mean=d[0] if d else None)
    mean = sum(d) / len(d)
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1))
    lo, hi = boot(d)
    return dict(name=name, n=len(d), mean=mean, lo=lo, hi=hi, sd=sd, p=signflip(d),
                mde=sd * 3.145 / math.sqrt(len(d)) if len(d) == 10 else sd * 2.8 * 1.15 / math.sqrt(len(d)))


def main():
    stage = sys.argv[1]
    M = {}
    for f in sorted(glob.glob(os.path.join(llm.OUT, "runs", stage, "*.json"))):
        R = json.load(open(f))
        M[(R["cell"], R["seed"])] = run_metrics(R)
    seeds = sorted({s for _, s in M})
    cells = sorted({c for c, _ in M})
    g = lambda c, k: (lambda M, s: M[(c, s)][k])
    lg = lambda c, k: (lambda M, s: math.log(M[(c, s)][k]))
    prim = [
        contrast(M, seeds, g("C1", "success"), g("C6", "success"), "H1 success C1 - C6"),
        contrast(M, seeds, lg("C1", "usd_per_solved"), lg("C6", "usd_per_solved"), "H2 log USD/solved C1/C6"),
        contrast(M, seeds, g("C1", "success"), g("C5", "success"), "H3ii success C1 - C5"),
        contrast(M, seeds, g("C2", "rec_net"), g("C1", "rec_net"), "H4 recycler net C2 - C1"),
        contrast(M, seeds, g("C1", "late_share"), g("C8", "late_share"), "H5 late entrant share C1 - C8"),
        contrast(M, seeds, g("C1", "pnew_low"), g("C1", "pnew_spec"), "H6 P(NEW) low - spec in C1"),
    ]
    ps = sorted([(c["p"], i) for i, c in enumerate(prim) if "p" in c])
    run_max = 0.0
    for rank, (p, i) in enumerate(ps):
        run_max = max(run_max, min(1.0, p * (len(ps) - rank)))
        prim[i]["p_holm"] = run_max
    sec = [
        contrast(M, seeds, g("C1", "success"), g("C3", "success"), "H3i success C1 - C3 (NI margin -0.075)"),
        contrast(M, seeds, g("C1", "success"), g("C7", "success"), "H1b success C1 - C7"),
        contrast(M, seeds, g("C1", "success"), g("AUT", "success"), "success C1 - AUT"),
        contrast(M, seeds, lg("C1", "usd_per_solved"), lg("AUT", "usd_per_solved"), "H2b log USD/solved C1/AUT"),
        contrast(M, seeds, lg("C1", "tok_per_solved"), lg("C6", "tok_per_solved"), "log tokens/solved C1/C6"),
        contrast(M, seeds, lg("C1", "tok_per_solved"), lg("AUT", "tok_per_solved"), "log tokens/solved C1/AUT"),
        contrast(M, seeds, g("C1", "rec_net"), lambda M, s: 0.0, "H4 recycler net in C1 (vs 0)"),
        contrast(M, seeds, g("C2", "rec_net"), lambda M, s: 0.0, "H4 recycler net in C2 (vs 0)"),
        contrast(M, seeds, g("C2", "share_rec"), g("C1", "share_rec"), "H4 recycler task share C2 - C1"),
        contrast(M, seeds, g("C2", "success"), g("C1", "success"), "H4 guard success C2 - C1 (> -0.05)"),
        contrast(M, seeds, g("C2", "late_net"), lambda M, s: 0.0, "H4 guard late entrant net in C2 (vs 0)"),
        contrast(M, seeds, g("C1", "share_rec"), g("C8", "share_rec"), "H5 recycler task share C1 - C8"),
        contrast(M, seeds, g("C2", "pnew_low"), g("C1", "pnew_low"), "H6b P(NEW) low C2 - C1"),
        contrast(M, seeds, g("C8", "pnew_low"), g("C1", "pnew_low"), "H6c P(NEW) low C8 - C1"),
        contrast(M, seeds, g("C4", "rec_net"), g("C3", "rec_net"), "expl recycler net C4 - C3"),
        contrast(M, seeds, g("C3", "success"), g("C5", "success"), "expl success C3 - C5"),
    ]
    keys = ["success", "success_all", "tok_per_solved", "usd_per_solved", "wtok_per_solved", "net_value",
            "share_spec", "share_gen", "share_low", "share_rec", "share_self", "acc_spec", "acc_gen", "acc_low",
            "acc_rec", "acc_self", "wcost_spec", "wcost_gen", "wcost_low", "wcost_self", "rec_gross", "rec_net",
            "rec_ids", "rec_deals_per_new_id", "rec_gross_per_done_id", "late_share", "late_net", "pnew_spec",
            "pnew_gen", "pnew_low", "kept_spec", "kept_gen", "kept_low", "hhi", "top_share_b1", "top_share_b2",
            "top_share_b3", "return_rate", "return_after_ok", "return_after_bad", "stars_ok", "stars_bad",
            "new_tag_share", "succ_haiku", "succ_sonnet", "selfshare_haiku", "selfshare_sonnet", "specshare_haiku",
            "specshare_sonnet", "selfacc_haiku", "selfacc_sonnet", "selfcost_haiku", "selfcost_sonnet",
            "parse_fail_rate", "api_fails", "usd_total"]
    table = {}
    for c in cells:
        table[c] = {}
        for k in keys:
            v = [M[(c, s)][k] for s in seeds if (c, s) in M and M[(c, s)][k] is not None]
            table[c][k] = sum(v) / len(v) if v else None
    out = dict(stage=stage, stub=llm.STUB, seeds=seeds, cells=cells, primary=prim, secondary=sec, means=table,
               per_run={f"{c}|{s}": v for (c, s), v in M.items()}, ledger_usd=llm.spent())
    json.dump(out, open(os.path.join(llm.OUT, f"results_{stage}.json"), "w"), indent=1)

    def f(v, pct=False):
        if v is None:
            return "n/a"
        return f"{100 * v:.1f}" if pct else (f"{v:.3g}" if abs(v) < 100 else f"{v:,.0f}")
    L = [f"# Results, stage {stage} ({'STUB, no model calls' if llm.STUB else 'OBSERVED LLM behaviour, SYNTHETIC market'})",
         "", f"Seeds: {seeds}. Ledger spend so far: ${llm.spent():.4f}. Cell means over seeds.", "",
         "| metric | " + " | ".join(cells) + " |", "|---|" + "---|" * len(cells)]
    pctk = {"success", "success_all", "return_rate", "return_after_ok", "return_after_bad", "new_tag_share",
            "late_share", "parse_fail_rate", "hhi"} | {k for k in keys if k.startswith(("share_", "acc_", "pnew_", "kept_", "top_", "succ_", "selfshare_", "specshare_", "selfacc_"))}
    for k in keys:
        L.append(f"| {k}{' %' if k in pctk else ''} | " + " | ".join(f(table[c][k], k in pctk) for c in cells) + " |")
    for title, cs in (("Primary contrasts (Holm over these six)", prim), ("Secondary and guard contrasts", sec)):
        L += ["", f"## {title}", "", "| contrast | n | mean | 95% CI | SD | MDE | p sign-flip | p Holm |", "|---|---|---|---|---|---|---|---|"]
        for c in cs:
            if "p" not in c:
                L.append(f"| {c['name']} | {c['n']} | {f(c.get('mean'))} | n/a | | | | |")
                continue
            L.append(f"| {c['name']} | {c['n']} | {c['mean']:.4g} | [{c['lo']:.4g}, {c['hi']:.4g}] | {c['sd']:.3g} | "
                     f"{c['mde']:.3g} | {c['p']:.4f} | {c.get('p_holm', float('nan')):.4f} |")
    open(os.path.join(llm.OUT, f"RESULTS_{stage}.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
