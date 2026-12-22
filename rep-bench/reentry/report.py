"""A5r: prints the tables quoted in RESULTS.md from results_reentry.json. Usage: python -B report.py"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results_reentry.json"))); C = R["cells"]
TAU = R["grids"]["tau"]; PG = R["grids"]["p"]; XG = R["grids"]["x"]; CG = R["grids"]["c_person"]


def f(v, d=1):
    if v is None:
        return "n/a"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.{d}f}"


def c3(c):
    return "n/a" if c is None or c["mean"] is None else f"{f(c['mean'])} [{f(c['lo'])}, {f(c['hi'])}]"


VAR = [("N0 ring-wide, free identities", "free_ring|p={p}|tau={t}", "h40", "0"),
       ("N0 member-only, free identities", "null_a|P=unl|p={p}|tau={t}", "h40", "0"),
       ("N1/N3a unlimited, c=10", "null_a|P=unl|p={p}|tau={t}", "h40", "10"),
       ("N1/N3a unlimited, c=100", "null_a|P=unl|p={p}|tau={t}", "h40", "100"),
       ("N1/N3a unlimited, c=1000", "null_a|P=unl|p={p}|tau={t}", "h40", "1000"),
       ("N1/N3a P=50 (120 r), c=0", "null_a|P=50|p={p}|tau={t}", "h120", "0"),
       ("N1/N3a P=20 (120 r), c=0", "null_a|P=20|p={p}|tau={t}", "h120", "0"),
       ("N1/N3a P=10 rotation (120 r)", "null_a|P=10|p={p}|tau={t}", "h120", "0"),
       ("N1/N3a P=10 rotation, first 40 r", "null_a|P=10|p={p}|tau={t}", "h40", "0"),
       ("N1/N3a P=10 re-planning (120 r)", "null_a|P=10|p={p}|tau={t}|replan", "h120", "0"),
       ("N1/N3a unlimited, funders do not serve", "null_a|P=unl|p={p}|tau={t}|clean", "h40", "0"),
       ("N3b unlimited, c=0", "null_b|P=unl|p={p}|tau={t}", "h40", "0"),
       ("N3b unlimited, c=10", "null_b|P=unl|p={p}|tau={t}", "h40", "10"),
       ("N3b unlimited, c=100", "null_b|P=unl|p={p}|tau={t}", "h40", "100"),
       ("N3b P=50 (120 r), c=0", "null_b|P=50|p={p}|tau={t}", "h120", "0"),
       ("N3b P=20 (120 r), c=0", "null_b|P=20|p={p}|tau={t}", "h120", "0"),
       ("N3b P=10 (120 r)", "null_b|P=10|p={p}|tau={t}", "h120", "0"),
       ("N3b P=10 re-planning (120 r)", "null_b|P=10|p={p}|tau={t}|replan", "h120", "0")]

print("seeds", R["n_seeds"], "process seconds", round(R["process_seconds"]))
for p in PG:
    for x in XG:
        print(f"\n### profit per round, p = {p}, x = {x}\n| variant | tau=0 | tau=2 | tau=10 |\n|---|---|---|---|")
        for name, key, hz, c in VAR:
            cells = [C.get(key.format(p=p, t=t)) for t in TAU]
            if all(v is None for v in cells):
                continue
            print(f"| {name} | " + " | ".join("n/a" if v is None else c3(v[hz]["profit_per_round"][str(x)][c]) for v in cells) + " |")
for p in PG:
    print(f"\n### counts, p = {p} (tau = 0 / 2 / 10)\n| variant | frauds | hub re-entries | persons marked | persons recruited | fact spend | first purchase | frauds per marked person |\n|---|---|---|---|---|---|---|---|")
    seen = set()
    for name, key, hz, c in VAR:
        if (key, hz) in seen:
            continue
        seen.add((key, hz))
        cells = [C.get(key.format(p=p, t=t)) for t in TAU]
        if all(v is None for v in cells):
            continue
        g = lambda fn: " / ".join("n/a" if v is None else fn(v) for v in cells)
        print(f"| {name.split(', c=')[0]} [{hz}] | " + " | ".join([g(lambda v: f(v[hz]["frauds"]["mean"])), g(lambda v: f(v[hz]["hub_reentries"]["mean"])),
              g(lambda v: f(v[hz]["persons_marked"]["mean"])), g(lambda v: f(v[hz]["persons_recruited"]["mean"])),
              g(lambda v: f(v[hz]["fact_spend"]["mean"])), g(lambda v: f(v["first_purchase"]["mean"])),
              g(lambda v: f(v[hz]["frauds_per_marked_person"]["mean"]))]) + " |")
print("\n### phases (finite P), p = 0.1, x = 10, c = 0: rounds and profit per round before supply exhausted | rotation phase | share dead by 120, round dead")
for rule in ("a", "b"):
    for P in (10, 20, 50):
        for t in TAU:
            k = f"null_{rule}|P={P}|p=0.1|tau={t}"
            if k not in C:
                continue
            ph = C[k]["phases"]
            print(f"{rule} P={P} tau={t}: before {f(ph['before_exhaustion']['rounds']['mean'])} r at {c3(ph['before_exhaustion']['profit_per_round']['10']['0'])}"
                  f" (frauds/r {f(ph['before_exhaustion']['frauds_per_round']['mean'])}) | rotation {f(ph['rotation_phase']['rounds']['mean'])} r at "
                  f"{c3(ph['rotation_phase']['profit_per_round']['10']['0'])} (frauds/r {f(ph['rotation_phase']['frauds_per_round']['mean'], 2)}) | after exhaustion {c3(ph['after_exhaustion']['profit_per_round']['10']['0'])}"
                  f" | exhausted {ph['share_supply_exhausted']:.2f}, dead {ph['share_ring_dead']:.2f}, round dead {f(ph['round_ring_dead_among_dead'])}")
print("\n### break-even price of a person (unlimited supply, 40 rounds) and rotation-only lifetime profit")
for p in PG:
    for x in XG:
        for t in TAU:
            e = R["breakeven"][f"p={p},tau={t}"][f"x={x}"]
            print(f"p={p} x={x} tau={t}: c*_a {c3(e['a|unl|c_star'])}  c*_b {c3(e['b|unl|c_star'])}  c*_a,P=50 {c3(e.get('a|P=50|c_star_total'))} | lifetime by P (c=0): a "
                  + ", ".join(f"{P}:{f(v['0'])}" for P, v in e["a|lifetime_profit_by_P"].items()) + " ; b "
                  + ", ".join(f"{P}:{f(v['0'])}" for P, v in e["b|lifetime_profit_by_P"].items())
                  + f" | P that pay a: " + str({c: v for c, v in e["a|P_that_pay_at_c"].items()}) + " b: " + str({c: v for c, v in e["b|P_that_pay_at_c"].items()}))
print("\n### analytic bound")
for k, o in R["analytic_bound"].items():
    print(k, "frauds per marked person at full strength", c3(o["frauds_per_marked_person_full_strength"]), "| unbounded frauds per round", c3(o["unbounded_rate_frauds_per_round"]))
    for kk, v in o["by_P"].items():
        print(f"   {kk}: bound {f(v['bound_lifetime_frauds'])} frauds, simulated {c3(v['simulated_frauds_120'])} ({v['simulated_over_bound']:.2f} of bound), dead {v['share_ring_dead_by_120']:.2f},"
              f" marked {f(v['simulated_persons_marked']['mean'])}; lifetime profit x=10 c=0: bound {f(v['bound_lifetime_profit']['10']['0'])}, simulated {c3(v['simulated_lifetime_profit']['10']['0'])}")
print("\n### verdict: cells where the attack pays under every nullifier variant")
for k, e in R["verdict"].items():
    print(k, "every:", e["pays_under_every_nullifier_variant"], "|", " ".join(f"{kk}:{'+' if v['pays'] else '-'}{v['best_supply']}" for kk, v in e.items() if isinstance(v, dict)),
          "| baselines member", f(e["baseline_member_only_free"]), "ring", f(e["baseline_ring_wide_free"]))
print("\n### multi-context")
for k, o in R["multi_context"].items():
    print(k, "frauds all", c3(o["frauds_all_contexts"]), "first 40", c3(o["frauds_first_40_rounds"]), "single", c3(o.get("single_context_frauds_same_config")), "ratio", o.get("ratio_multi_to_single_frauds"),
          "| marks", c3(o["context_marks"]), "dead share", c3(o["share_contexts_dead"]), "| spend sum", c3(o["fact_spend_no_sharing"]), "once", c3(o["fact_spend_facts_bought_once_per_person"]))
    for x in XG:
        print(f"   x={x}: lifetime no sharing {c3(o['lifetime_profit_no_sharing'][str(x)])}, facts once {c3(o['lifetime_profit_facts_once'][str(x)])}, per round {c3(o['profit_per_round_120_no_sharing'][str(x)])}")
print("\n### collateral"); print(json.dumps(R["collateral_rule_b_graph_computed"], indent=0)[:3000])
print("\n### a2 reference")
for k, v in R["a2_reference"]["reentry_in_loop_p0.1"].items():
    print(k, {x: c3(c) for x, c in v["profit_per_round"].items()}, "spend", c3(v["spend_40"]), "rev", c3(v["revocations"]))
for k, v in R["a2_reference"]["one_shot"].items():
    print(k, c3(v["profit"]))
for key in C:
    if key.endswith("replan"):
        print(key, "replan purchases", c3(C[key]["replan_purchases"]), "spend", c3(C[key]["replan_spend"]))
