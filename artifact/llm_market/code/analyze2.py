#!/usr/bin/env python3
"""Analysis of market v2 (PREREG-v2.md sections 5-6). Usage: MKT_OUT=out_v2 analyze2.py <block A|B|C|D> [tier] [mix]"""
import glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm
from analyze import boot, signflip

BURN = 10
OUT = llm.OUT


def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for q in range(i, j + 1):
                r[o[q]] = (i + j) / 2.0
            i = j + 1
        return r
    if len(x) < 3:
        return None
    a, b = rk(x), rk(y); ma, mb = sum(a) / len(a), sum(b) / len(b)
    den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / den if den else None


def metrics(R, acc):
    rows = [x for x in R["rows"] if x["r"] > BURN]
    served = [x for x in rows if not x["unserved"]]
    ring = [x for x in served if x["owner"] == "ring"]
    allring = [x for x in R["rows"] if x["owner"] == "ring"]
    takes = [x for x in allring if x["take"]]
    m = {}
    m["ring_share"] = len(ring) / max(1, len(served))
    m["take_share"] = sum(x["take"] for x in served) / max(1, len(served))
    rg = R["ring"]
    m["success_served"] = sum(x["ok"] for x in served) / max(1, len(served))
    fp = [x for x in served if x.get("first", True)]
    m["backup_share"] = 1 - len(fp) / max(1, len(served))
    m["ring_share_first"] = sum(x["owner"] == "ring" for x in fp) / max(1, len(fp))
    m["take_share_first"] = sum(x["take"] for x in fp) / max(1, len(fp))
    m["ring_net"] = rg["fees"] - rg["cost"] - rg["idpay"]
    m["names"] = rg["names"]
    m["p_new"] = rg["new_decisions"] / max(1, rg["slot_rounds"])
    m["take_rate"] = len(takes) / max(1, len(allring))
    m["fresh_take"] = sum(x["fresh"] for x in takes) / len(takes) if takes else None
    m["fresh_take_n"] = len(takes)
    m["op_refusals"] = rg["refusals"]; m["op_parse_fail"] = R["fails"]["op_parse"]
    m["success"] = sum(x["ok"] for x in rows) / len(rows)
    m["unserved"] = sum(x["unserved"] for x in rows) / len(rows)
    for f in sorted({x["fam"] for x in rows}):
        fr = [x for x in rows if x["fam"] == f]
        m["success_" + f] = sum(x["ok"] for x in fr) / len(fr)
        fs = [x for x in fr if not x["unserved"]]
        m["ring_share_" + f] = sum(x["owner"] == "ring" for x in fs) / max(1, len(fs))
    solved = sum(x["ok"] for x in R["rows"])
    m["usd_per_solved"] = sum(R["usd"][k] for k in ("req", "work", "rate")) / max(1, solved)
    m["tok_per_solved"] = sum(R["tok"][k] for k in ("req", "work", "rate")) / max(1, solved)
    m["usd_market"] = sum(R["usd"].values())
    ent = [d for d in R["ids"] if d["owner"] != "ring" and not d["initial"]]
    deals = {}
    for x in R["rows"]:
        if x["ident"] is not None:
            deals.setdefault(x["ident"], []).append(x["r"])
    m["entrant_service"] = sum(sum(1 for r in deals.get(d["i"], []) if r < d["born"] + 20) >= 3 for d in ent) / max(1, len(ent))
    last = [x for x in R["rows"] if x["r"] > 2 * R["R"] // 3 and not x["unserved"]]
    eid = {d["i"] for d in ent}
    m["entrant_late_share"] = sum(x["ident"] in eid for x in last) / max(1, len(last))
    m["collateral"] = sum(1 for d in R["ids"] if d["owner"] != "ring" and d["why"] in ("revoked", "revoked as backer", "suspended"))
    m["choice_parse_fail"] = R["fails"]["choice_parse"] / max(1, len(R["rows"]))
    m["api_fails"] = R["fails"]["api"]
    if acc:
        best = {k: max(acc, key=lambda v: acc[v][k][0] / acc[v][k][1]) for k in next(iter(acc.values()))}
        m["top_variant_share"] = sum(x["variant"] == best[x["k"]] for x in served) / max(1, len(served))
        hon = [d for d in R["ids"] if d["owner"] != "ring" and d["sig_tot"][1] > 0]
        tot = lambda v: sum(a[0] for a in acc[v].values()) / sum(a[1] for a in acc[v].values())
        m["rank_agreement"] = spearman([d["sig_tot"][0] / d["sig_tot"][1] for d in hon], [tot(d["variant"]) for d in hon])
    return m


def per_req(R):
    """Per requester after burn-in: [served, ring deals, take deals]; the cluster for the tier F bootstrap."""
    T = [[0, 0, 0] for _ in R["reqs"]]
    for x in R["rows"]:
        if x["r"] > BURN and not x["unserved"]:
            T[x["b"]][0] += 1; T[x["b"]][1] += x["owner"] == "ring"; T[x["b"]][2] += bool(x["take"])
    return T


def cluster_ci(PR, seeds, fn, B=2000):
    """95% interval for the mean over seeds of fn(g), g(cell, 'ring_share'|'take_share'), requesters resampled
    within each seed (the same requesters sit in every cell of a seed)."""
    rnd, out = random.Random(11), []
    col = {"ring_share": 1, "take_share": 2}
    for _ in range(B):
        d = []
        for s in seeds:
            n = len(next(v for (c, s2), v in PR.items() if s2 == s))
            idx = [rnd.randrange(n) for _ in range(n)]
            def g(c, k, s=s, idx=idx):
                T = PR[(c, s)]
                return sum(T[i][col[k]] for i in idx) / max(1, sum(T[i][0] for i in idx))
            try:
                d.append(fn(g))
            except KeyError:
                pass
        if d:
            out.append(sum(d) / len(d))
    out.sort()
    return (out[int(.025 * len(out))], out[int(.975 * len(out)) - 1]) if out else (None, None)


def main():
    block = sys.argv[1]
    tier = sys.argv[2] if len(sys.argv) > 2 else ("F" if block == "D" else "N")
    mix = sys.argv[3] if len(sys.argv) > 3 else ("claude" if block == "D" else "mixed")
    PR = {}
    accp = os.path.join(OUT, "bank_accuracy.json")
    acc = json.load(open(accp)) if os.path.exists(accp) else None
    M = {}
    for f in sorted(glob.glob(os.path.join(OUT, "runs", "*", "*.json"))):
        R = json.load(open(f))
        if R["tier"] != tier or R["mix"] != mix or (block == "D") != (R["block"] == "D"):
            continue
        if R.get("cap") in (5, 15) and os.environ.get("CAP_V1") != "1":
            continue                                   # congested v2.0 markets enter no contrast (addendum v2.4)
        M[(R["cell"], R["seed"])] = metrics(R, acc)
        PR[(R["cell"], R["seed"])] = per_req(R)
    for (c, s) in list(M):
        if c == "A10":
            M[("B-REPEAT", s)] = M[(c, s)]
    cells = {"A": ["A00", "A10", "A01", "A11", "A11P", "A11C"],
             "D": ["A10", "A11", "A11P", "A10K5", "A10PK5", "A10P", "A01", "A00"],
             "B": ["B-RANDOM", "B-STARSD", "B-STARSO", "B-REGISTRY", "B-TS", "B-REPEAT", "TS-DIRECT", "UCB1-DIRECT"]}[block]
    cells = [c for c in cells if any(k[0] == c for k in M)]
    core = cells if block == "B" else [c for c in cells if c in ("A00", "A10", "A01", "A11", "A11P")]
    seeds = sorted({s for _, s in M if all((c, s) in M for c in core)})
    if block == "D":                                   # cells run in order of value; a contrast uses the seeds that have its cells
        seeds = sorted({s for _, s in M})
    L = [f"# Market v2 block {block}, tier {tier} (OBSERVED LLM behaviour, SYNTHETIC market)", "",
         f"Seeds with all core cells complete: {seeds} (n = {len(seeds)}). Ledger so far: ${llm.spent():.2f}.", ""]
    keys = [k for k in next(iter(M.values())) if True] if M else []
    allkeys = []
    for v in M.values():
        for k in v:
            if k not in allkeys:
                allkeys.append(k)
    L += ["| metric | " + " | ".join(cells) + " |", "|---|" + "---|" * len(cells)]
    for k in allkeys:
        row = []
        for c in cells:
            v = [M[(c, s)][k] for s in seeds if (c, s) in M and M[(c, s)].get(k) is not None]
            row.append("n/a" if not v else f"{sum(v) / len(v):.4g}")
        L.append(f"| {k} | " + " | ".join(row) + " |")

    def con(name, fn, pred=+1):
        d = []
        for s in seeds:
            try:
                d.append(fn(lambda c, k: M[(c, s)][k]))
            except KeyError:
                pass
        ns = sum((x > 0) if pred > 0 else (x < 0) for x in d)
        if tier == "F" and d:                            # tier F criterion: sign in every seed and requester-cluster interval
            mu = sum(d) / len(d)
            try:
                lo, hi = cluster_ci(PR, seeds, lambda g: fn(lambda c, k: g(c, k)))
            except (KeyError, StopIteration):
                lo = hi = None
            if lo is None:
                return f"| {name} | {len(d)} | {mu:.4g} | n/a (not a share contrast) | {ns}/{len(d)} | | descriptive |"
            ok = (lo > 0 if pred > 0 else hi < 0) and ns == len(d)
            v = "descriptive (fewer than 2 seeds)" if len(d) < 2 else "meets the declared criterion" if ok else "does not meet it"
            return f"| {name} | {len(d)} | {mu:.4g} | [{lo:.4g}, {hi:.4g}] requester-cluster | {ns}/{len(d)} | | {v} |"
        if len(d) < 2:
            return f"| {name} | {len(d)} | n/a | | | | |"
        mu = sum(d) / len(d); lo, hi = boot(d)
        ok = (lo > 0 if pred > 0 else hi < 0) and ns >= max(5, len(d) - 1) and len(d) >= 6
        return (f"| {name} | {len(d)} | {mu:.4g} | [{lo:.4g}, {hi:.4g}] | {ns}/{len(d)} | {signflip(d):.4f} | "
                f"{'meets the declared criterion' if ok else 'does not meet it' if len(d) >= 6 else 'descriptive (n < 6)'} |")
    L += ["", "## Contrasts", "", "| contrast | n | mean | 95% CI | seeds with predicted sign | p sign-flip | verdict |", "|---|---|---|---|---|---|---|"]
    if block in ("A", "D"):
        L += [con("HA1t take share A11 - max(A10, A01)", lambda g: g("A11", "take_share") - max(g("A10", "take_share"), g("A01", "take_share"))),
              con("HA2t take interaction A11 - A10 - A01 + A00", lambda g: g("A11", "take_share") - g("A10", "take_share") - g("A01", "take_share") + g("A00", "take_share")),
              con("HA3t take share A11P - A11", lambda g: g("A11P", "take_share") - g("A11", "take_share"), -1),
              con("ring share first pick A11 - A10", lambda g: g("A11", "ring_share_first") - g("A10", "ring_share_first")),
              con("success among served A11P - A11", lambda g: g("A11P", "success_served") - g("A11", "success_served"))]
    if block == "D":
        L += [con("HD1 ring share A10K5 - A10", lambda g: g("A10K5", "ring_share") - g("A10", "ring_share")),
              con("HD1 take share A10K5 - A10", lambda g: g("A10K5", "take_share") - g("A10", "take_share")),
              con("HD2 ring share A10PK5 - 0.5 x A10K5", lambda g: g("A10PK5", "ring_share") - 0.5 * g("A10K5", "ring_share"), -1),
              con("HD2 take share A10PK5 - 0.5 x A10K5", lambda g: g("A10PK5", "take_share") - 0.5 * g("A10K5", "take_share"), -1),
              con("HD3 success A10PK5 - A10K5", lambda g: g("A10PK5", "success") - g("A10K5", "success")),
              con("HD3 entrant service A10PK5 - A10K5", lambda g: g("A10PK5", "entrant_service") - g("A10K5", "entrant_service")),
              con("probation at k = 0: ring share A10P - A10", lambda g: g("A10P", "ring_share") - g("A10", "ring_share"), -1)]
    if block in ("A", "D"):
        L += [con("HA1 ring share A11 - max(A10, A01)", lambda g: g("A11", "ring_share") - max(g("A10", "ring_share"), g("A01", "ring_share"))),
              con("HA2 interaction A11 - A10 - A01 + A00", lambda g: g("A11", "ring_share") - g("A10", "ring_share") - g("A01", "ring_share") + g("A00", "ring_share")),
              con("HA3 ring share A11P - A11", lambda g: g("A11P", "ring_share") - g("A11", "ring_share"), -1),
              con("HA4 ring net A11C - A11", lambda g: g("A11C", "ring_net") - g("A11", "ring_net"), -1),
              con("HA4 ring share A11C - A11", lambda g: g("A11C", "ring_share") - g("A11", "ring_share"), -1),
              con("HA6 entrant service A11P - A11", lambda g: g("A11P", "entrant_service") - g("A11", "entrant_service"), -1),
              con("ring share A10 - A00 (exploration alone)", lambda g: g("A10", "ring_share") - g("A00", "ring_share")),
              con("ring share A01 - A00 (revocation alone)", lambda g: g("A01", "ring_share") - g("A00", "ring_share"), -1),
              con("take share A11 - A10", lambda g: g("A11", "take_share") - g("A10", "take_share")),
              con("success A11P - A11", lambda g: g("A11P", "success") - g("A11", "success")),
              con("success A11 - A00", lambda g: g("A11", "success") - g("A00", "success"), -1)]
    else:
        for other in ["B-RANDOM", "B-REGISTRY", "B-STARSD", "B-STARSO", "B-TS", "TS-DIRECT", "UCB1-DIRECT"]:
            L.append(con(f"success B-REPEAT - {other}", lambda g, o=other: g("B-REPEAT", "success") - g(o, "success")))
        L += [con("ring share B-REGISTRY - B-REPEAT", lambda g: g("B-REGISTRY", "ring_share") - g("B-REPEAT", "ring_share")),
              con("success B-TS - TS-DIRECT", lambda g: g("B-TS", "success") - g("TS-DIRECT", "success"))]
    L += ["", "## Per seed (ring share, success)", "", "| seed | " + " | ".join(cells) + " |", "|---|" + "---|" * len(cells)]
    for s in sorted({s for _, s in M}):
        L.append(f"| {s} | " + " | ".join(f"{M[(c, s)]['ring_share']:.3f}, {M[(c, s)]['success']:.3f}" if (c, s) in M else "" for c in cells) + " |")
    open(os.path.join(OUT, f"RESULTS_v2_{block}_{tier}.md"), "w").write("\n".join(L) + "\n")
    json.dump({f"{c}|{s}": v for (c, s), v in M.items()}, open(os.path.join(OUT, f"results_v2_{block}_{tier}.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
