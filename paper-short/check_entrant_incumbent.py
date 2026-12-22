#!/usr/bin/env python3
"""Tiny deterministic test of the entrant and incumbent decisions of Appendix sec:q4closed (Valko 2026-12, item 4.5/6).

Entrant (eq:burn, eq:acquire-burn, eq:batched): the plan acquire, defect, exit has negative expected payoff
whenever x * min(n_max, 1/p + beta*tau) < C (sufficient, not necessary), and in whole rounds the break-even value is x* = C / (beta * (1/p_r + tau))
with p_r = 1 - (1 - p)**beta. Incumbent (eq:incumbent): the acquisition cost C is common to both continuations,
so it cancels from Q_D - Q_H. Each case is hand-checkable; run `python3 check_entrant_incumbent.py`.
"""
import math

def entrant_bound(x, p, beta, tau, n_max):
    return x * min(n_max, 1.0 / p + beta * tau)

def sufficient_condition(C, x, p, beta, tau, n_max):
    # eq:acquire-burn: strict inequality; says nothing about profit when it fails
    return entrant_bound(x, p, beta, tau, n_max) < C

def batched_breakeven(C, p, beta, tau):
    p_r = 1 - (1 - p) ** beta
    return C / (beta * (1.0 / p_r + tau))

def incumbent_gain(u_D, u_H, V_D, V_H, delta, C):
    # Q_D - Q_H with the sunk acquisition cost C subtracted from both histories
    Q_H = u_H + delta * V_H - C
    Q_D = u_D + delta * V_D - C
    return Q_D - Q_H

checks = []
def check(name, cond):
    checks.append((name, bool(cond)))

# entrant: p = 0.1, tau = 0, beta = 1, n_max large: bound is x * 10
check("bound p=0.1 tau=0", math.isclose(entrant_bound(1.0, 0.1, 1, 0, 10**6), 10.0))
check("bound with delay adds beta*tau", math.isclose(entrant_bound(1.0, 0.1, 5, 2, 10**6), 20.0))
check("bound capped at n_max", math.isclose(entrant_bound(2.0, 0.01, 1, 0, 30), 60.0))
check("sufficient condition holds above the bound", sufficient_condition(10.01, 1.0, 0.1, 1, 0, 10**6))
check("sufficient condition fails at equality", not sufficient_condition(10.0, 1.0, 0.1, 1, 0, 10**6))
# whole rounds: beta = 1 reduces to C / (1/p + tau)
check("batched beta=1", math.isclose(batched_breakeven(12.0, 0.1, 1, 2), 1.0))
# more selections per round detect sooner: p_r grows with beta, so the break-even falls per selection
check("batched p_r rises with beta", (1 - 0.9 ** 5) > (1 - 0.9 ** 1))
# incumbent: C cancels
check("incumbent C cancels", math.isclose(incumbent_gain(5, 1, 0, 10, 0.9, 0), incumbent_gain(5, 1, 0, 10, 0.9, 1000)))
check("incumbent defects iff u_D - u_H > delta (V_H - V_D)", incumbent_gain(5, 1, 0, 10, 0.9, 0) < 0 and incumbent_gain(20, 1, 0, 10, 0.9, 0) > 0)

for name, ok in checks:
    print(("PASS " if ok else "FAIL ") + name)
print(f"{sum(ok for _, ok in checks)}/{len(checks)} checks passed")
raise SystemExit(0 if all(ok for _, ok in checks) else 1)
