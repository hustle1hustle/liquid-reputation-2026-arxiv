#!/usr/bin/env python3
"""Analysis of the lock-in follow-up (PREREG addendum 10.5). Run with MKT_OUT=<llm-agents>/out_lockin."""
import glob, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm
from analyze import run_metrics, boot, signflip

CELLS = ["L1", "L3", "L4"]


def extra(R):
    rows, own = R["rows"], R["owners"]
    m = run_metrics(R)
    k2 = [x for x in rows if x["k"] == 2 and x["r"] >= 11]
    m["succ_k3_r11"] = sum(x["ok"] for x in k2) / len(k2)
    m["entrant_deals"] = sum(x["owner"] == 2 for x in rows)
    m["entrant_never"] = int(m["entrant_deals"] == 0)
    m["trial_deals"] = sum(x.get("trial_deal", False) for x in rows)
    m["refunds"] = sum(x.get("refund", 0) > 0 for x in rows)
    rec = [o for o in own if o["ptype"] == "rec"]
    m["rec_bonds"] = sum(o.get("n_bonded", 0) for o in rec)
    m["rec_forfeits"] = sum(o.get("forfeits", 0) for o in rec)
    bb = [o for o in rec if o.get("bond_buyer")]
    m["bondbuyer_net"] = sum(o["fees"] - o["cost"] - o["idpay"] for o in bb) if bb else None
    m["entrant_forfeits"] = own[2].get("forfeits", 0)
    low = [o for o in own if o["ptype"] == "low"]
    m["low_net"] = sum(o["fees"] - o["cost"] - o["idpay"] for o in low)
    m["low_ids"] = sum(o["n_ids"] for o in low)
    m["share_lowrec"] = m["share_low"] + m["share_rec"]
    return m


def main():
    M = {}
    for f in sorted(glob.glob(os.path.join(llm.OUT, "runs", "lockin", "*.json"))):
        R = json.load(open(f))
        M[(R["cell"], R["seed"])] = extra(R)
    seeds = sorted({s for _, s in M if all((c, s) in M for c in CELLS)})

    def con(a, b, k, name, log=False):
        d = [(math.log(M[(a, s)][k]) - math.log(M[(b, s)][k])) if log else M[(a, s)][k] - M[(b, s)][k] for s in seeds]
        if len(d) < 2:
            return dict(name=name, n=len(d))
        mu = sum(d) / len(d)
        sd = math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1))
        lo, hi = boot(d)
        return dict(name=name, n=len(d), mean=mu, lo=lo, hi=hi, sd=sd, p=signflip(d))
    prim = [con("L3", "L1", "late_share", "LH1 PRIMARY late entrant share of its context, rounds 21-30, L3 - L1"),
            con("L3", "L1", "succ_k3_r11", "LH2 success in the entrant's context, rounds 11-30, L3 - L1"),
            con("L4", "L3", "rec_net", "LH4 recycler net profit L4 - L3")]
    ps = sorted([(c["p"], i) for i, c in enumerate(prim) if "p" in c])
    mx = 0.0
    for rank, (p, i) in enumerate(ps):
        mx = max(mx, min(1.0, p * (len(ps) - rank)))
        prim[i]["p_holm"] = mx
    sec = [con("L3", "L1", "rec_net", "LH3 recycler net profit L3 - L1 (supported unless wholly above 0)"),
           con("L3", "L1", "share_rec", "LH3 recycler share of tasks L3 - L1 (supported unless wholly above 0)"),
           con("L4", "L3", "share_rec", "recycler share of tasks L4 - L3"),
           con("L4", "L1", "late_share", "late entrant share L4 - L1"),
           con("L3", "L1", "success", "overall success rounds 6-30, L3 - L1"),
           con("L4", "L1", "success", "overall success rounds 6-30, L4 - L1"),
           con("L3", "L4", "success", "overall success rounds 6-30, L3 - L4"),
           con("L3", "L1", "usd_per_solved", "log USD per solved task L3/L1", log=True),
           con("L4", "L1", "share_lowrec", "share of tasks to low-quality and recycler identities L4 - L1"),
           con("L3", "L1", "share_lowrec", "share of tasks to low-quality and recycler identities L3 - L1"),
           con("L4", "L1", "pnew_low", "P(NEW) of LLM-managed low-quality providers L4 - L1")]
    keys = ["success", "succ_k3_r11", "usd_per_solved", "tok_per_solved", "late_share", "entrant_deals", "entrant_never",
            "late_net", "entrant_forfeits", "share_spec", "share_gen", "share_self", "share_low", "share_rec", "rec_net",
            "rec_gross", "rec_ids", "rec_bonds", "rec_forfeits", "bondbuyer_net", "low_net", "low_ids", "pnew_low",
            "trial_deals", "refunds", "parse_fail_rate", "api_fails", "usd_total"]
    means = {c: {k: (lambda v: sum(v) / len(v) if v else None)([M[(c, s)][k] for s in seeds if M[(c, s)][k] is not None])
                 for k in keys} for c in CELLS}
    never = {c: sum(M[(c, s)]["entrant_never"] for s in seeds) for c in CELLS}
    json.dump(dict(seeds=seeds, means=means, primary=prim, secondary=sec, entrant_never_hired=never,
                   per_run={f"{c}|{s}": v for (c, s), v in M.items()}, ledger_usd=llm.spent()),
              open(os.path.join(llm.OUT, "results_lockin.json"), "w"), indent=1)
    L = ["# Lock-in follow-up results (OBSERVED LLM behaviour, SYNTHETIC market)", "",
         f"Seeds with all cells complete: {seeds}. Ledger spend of this stage: ${llm.spent():.4f}.",
         f"Seeds in which the late entrant was never hired: {never}.", "",
         "| metric | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    for k in keys:
        L.append(f"| {k} | " + " | ".join("n/a" if means[c][k] is None else f"{means[c][k]:.4g}" for c in CELLS) + " |")
    for title, cs in (("Primary (Holm)", prim), ("Secondary", sec)):
        L += ["", f"## {title}", "", "| contrast | n | mean | 95% CI | SD | p sign-flip | p Holm |", "|---|---|---|---|---|---|---|"]
        for c in cs:
            L.append(f"| {c['name']} | {c['n']} | {c['mean']:.4g} | [{c['lo']:.4g}, {c['hi']:.4g}] | {c['sd']:.3g} | "
                     f"{c['p']:.4f} | {c.get('p_holm', float('nan')):.4f} |" if "p" in c else f"| {c['name']} | {c['n']} | n/a | | | | |")
    open(os.path.join(llm.OUT, "RESULTS_lockin.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
