"""Exact fixtures for the sufficient-price proposition.

    python -B test_fresh_start_fixtures.py

No simulation and no stored data: exact rational arithmetic and exhaustive enumeration. Each fixture protects one
mathematical distinction of Section 5 / Appendix "The price of a fresh start":
  1. delay counterexample: below the sufficient price the delay of revocation changes the sign of profit;
  2. absorption: with coalition-wide revocation the process stops, so the long-run rate of fraud is zero;
  3. accounting: the two break-even fees make the specified mean payoff zero, each under its own charging rule;
  4. probation: exposure caps with immediate and delayed feedback, the per-round cap, the bond-loss probability;
  5. unrecorded failures: the bound needs a conditional recording probability; a marginal one fails.
"""
from fractions import Fraction as Fr
from itertools import product
from math import comb

FAILS = []


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        FAILS.append(name)


# ---------- 1. delay counterexample ----------
def episode_profit(cap, x, c, p, immediate):
    """One identity, at most `cap` frauds, one per round, each worth x, detected independently w.p. p, price c.
    immediate=True: revoked right after its first detected fraud. immediate=False: revocation delayed past all frauds."""
    if not immediate:
        return cap * x - c
    exp_frauds = sum((1 - p) ** (k - 1) for k in range(1, cap + 1))     # E[min(G, cap)] = sum_k P(G >= k)
    return exp_frauds * x - c


def enumerate_min_G(cap, p):
    """E[min(G, cap)] by exhaustive enumeration of the detection flags (independent check of the closed form)."""
    tot = Fr(0)
    for flags in product((0, 1), repeat=cap):
        pr = Fr(1)
        for f in flags:
            pr *= p if f else (1 - p)
        g = next((k + 1 for k, f in enumerate(flags) if f), cap)
        tot += pr * min(g, cap)
    return tot


p = Fr(1, 2)
imm = episode_profit(10, Fr(1), Fr(3), p, True)
dly = episode_profit(10, Fr(1), Fr(3), p, False)
check("delay counterexample: immediate revocation gives exactly -1.001953125", imm == Fr(-1001953125, 10**9) and float(imm) == -1.001953125)
check("delay counterexample: E[min(G,10)] = 2(1 - 2^-10) = 1.998046875, closed form equals enumeration",
      enumerate_min_G(10, p) == 2 * (1 - Fr(1, 2**10)) == Fr(1998046875, 10**9))
check("delay counterexample: delayed revocation gives exactly +7", dly == 7)
check("delay counterexample: the sign differs although price, cap and detection probability are the same", imm < 0 < dly)
check("delay counterexample: the price 3 is below the sufficient price x*l = 10, so claim (i) is silent", Fr(3) < 10 * Fr(1))
check("sufficient price: at c = x*l = 10 neither timing has positive profit",
      episode_profit(10, Fr(1), Fr(10), p, True) <= 0 and episode_profit(10, Fr(1), Fr(10), p, False) <= 0)

# ---------- 2. absorption ----------
def expected_frauds_one_slot(H, p):
    """M = L = 1, immediate revocation: generation j exists iff the j-1 earlier frauds were all detected."""
    return sum(p ** (j - 1) for j in range(1, H + 1))


for H in (1, 5, 50, 400):
    check(f"absorption: E[F(H)] = 2(1 - 2^-H) at H = {H}", expected_frauds_one_slot(H, p) == 2 * (1 - Fr(1, 2**H)))
check("absorption: E[F(H)] is bounded by M L (1-p)^(-M L) = 2 for every H", all(expected_frauds_one_slot(H, p) <= 2 for H in range(1, 200)))
check("absorption: E[F(H)]/H decreases to zero (below 1e-2 at H = 400)", expected_frauds_one_slot(400, p) / 400 < Fr(1, 100))


def recycling_bound(M, L, p):
    return M * L * (1 - p) ** (-(M * L))


def memory_bound(M, L, p):
    return M * L * (1 - p) ** (-L)


check("bounds: recycling bound / memory bound = (1-p)^(-(M-1)L)",
      recycling_bound(10, 15, Fr(1, 10)) / memory_bound(10, 15, Fr(1, 10)) == (1 - Fr(1, 10)) ** (-(9 * 15)))
check("calibration: 0.9^150 is about 1.4e-7", 1.3e-7 < float((1 - Fr(1, 10)) ** 150) < 1.4e-7)
check("calibration: memory bound at M=10, L=15, p=0.1 is about 729", 728 < float(memory_bound(10, 15, Fr(1, 10))) < 730)

# ---------- 3. accounting ----------
def fee_all(x, EF, EC, EN):
    return (x * EF - EC) / EN if EN > 0 else None


def fee_renew(x, EF, EC, EN, M):
    return (x * EF - EC) / (EN - M) if EN - M > 0 else None


def mean_payoff(x, runs, fee, charge_all):
    """runs: list of (F, C, N, M). Mean over runs of x F - C - fee * (N or N - M)."""
    return sum(x * F - C - fee * (N if charge_all else N - M) for F, C, N, M in runs) / len(runs)


runs = [(Fr(300), Fr(800), Fr(20), Fr(10)), (Fr(450), Fr(1300), Fr(32), Fr(10)), (Fr(120), Fr(100), Fr(12), Fr(10))]
x = Fr(10)
EF, EC, EN = (sum(r[i] for r in runs) / len(runs) for i in range(3))
fa, fr = fee_all(x, EF, EC, EN), fee_renew(x, EF, EC, EN, Fr(10))
check("accounting: fee with every identity charged makes the mean payoff zero under that rule", mean_payoff(x, runs, fa, True) == 0)
check("accounting: fee with the first M exempt makes the mean payoff zero under that rule", mean_payoff(x, runs, fr, False) == 0)
check("accounting: the two fees differ, and each leaves a nonzero payoff under the other rule",
      fa != fr and mean_payoff(x, runs, fa, False) != 0 and mean_payoff(x, runs, fr, True) != 0)
s_hat = sum(r[0] for r in runs) / sum(r[2] for r in runs); f_hat = sum(r[1] for r in runs) / sum(r[2] for r in runs)
check("accounting: fee with every identity charged equals x*s_hat - f_hat (ratio of totals)", fa == x * s_hat - f_hat)
check("accounting: it is not the mean of per-run ratios", fa != sum((x * F - C) / N for F, C, N, M in runs) / len(runs))
check("accounting: no recruitment beyond the first M gives an undefined renewal fee, not a number", fee_renew(x, Fr(50), Fr(0), Fr(10), Fr(10)) is None)
check("accounting: a negative fee means the fixed plan loses with identities free", fee_all(x, Fr(1), Fr(50), Fr(10)) < 0)

# ---------- 4. probation ----------
def max_deals_never_succeeds(c0, n, r, rounds=200):
    """Largest number of deals of an identity that never succeeds, over all schedules d_t <= c0: every deal fails; the
    outcome of round t is on record from round t + r + 1; the identity is suspended once n failures are on record."""
    served, total, t = [], 0, 0
    while t < rounds:
        on_record = sum(served[: max(0, t - r)])
        if on_record >= n:
            break
        served.append(c0); total += c0; t += 1          # serving the cap every round is the worst case
    return total


def cap(c0, n, r):
    return n - 1 + c0 * (r + 1)


worst_ok, sched_ok = True, True
for c0 in (1, 2, 3, 5):
    for n in (1, 2, 3, 4):
        for r in (0, 1, 2, 5):
            w = max_deals_never_succeeds(c0, n, r)
            worst_ok &= (w <= cap(c0, n, r))
check("probation: an identity that never succeeds serves at most n - 1 + c0 (r + 1) deals (greedy schedule, 64 settings)", worst_ok)


def exhaustive_max(c0, n, r, horizon):
    best = 0
    for sched in product(range(c0 + 1), repeat=horizon):
        tot = 0
        for t, d in enumerate(sched):
            if sum(sched[: max(0, t - r)]) >= n:
                break
            tot += d
        best = max(best, tot)
    return best


for c0, n, r, hz in ((1, 2, 0, 6), (2, 2, 0, 5), (2, 3, 1, 6), (1, 2, 2, 7), (3, 2, 1, 5)):
    sched_ok &= (exhaustive_max(c0, n, r, hz) == cap(c0, n, r))
check("probation: the cap is attained and never exceeded over all schedules (exhaustive, 5 settings)", sched_ok)
check("probation (1, 3, 2): immediate cap 2 and sufficient price 20 at x = 10", cap(1, 2, 0) == 2 and 10 * cap(1, 2, 0) == 20)
check("probation (1, 3, 2): cap 7 and sufficient price 70 when outcomes arrive five rounds late", cap(1, 2, 5) == 7 and 10 * cap(1, 2, 5) == 70)
check("probation: the delayed sufficient price is above the immediate one for every r > 0", all(cap(1, 2, r) > cap(1, 2, 0) for r in range(1, 10)))


def coalition_deals_in_round(M, c0, names_per_slot_in_round):
    """Deals a coalition can take in one round from identities on probation when each slot may hold
    `names_per_slot_in_round` successive names within the round, each name capped at c0."""
    return M * names_per_slot_in_round * c0


check("probation: with a slot refilled only at a round boundary (one name per slot per round) the coalition takes M c0",
      all(coalition_deals_in_round(M, c0, 1) == M * c0 for M in (1, 10) for c0 in (1, 3)))
check("probation: a cap attached to the name alone is passed when a slot opens two names in one round (why the slot rule is stated)",
      all(coalition_deals_in_round(M, c0, 2) > M * c0 for M in (1, 10) for c0 in (1, 3)))


def bond_loss(g, n, q):
    m = g + n - 1
    return sum(comb(m, k) * q**k * (1 - q) ** (m - k) for k in range(g))


def bond_loss_stopping(g, n, q):
    """Probability that n failures come before g successes, by recursion on the stopping rule."""
    def f(s, fl):
        if s == g:
            return Fr(0)
        if fl == n:
            return Fr(1)
        return q * f(s + 1, fl) + (1 - q) * f(s, fl + 1)
    return f(0, 0)


check("bond: stopping rule equals the binomial tail for (g, n) = (3, 2) at q = 0.95 and 0.7",
      bond_loss(3, 2, Fr(95, 100)) == bond_loss_stopping(3, 2, Fr(95, 100)) == Fr(2243, 160000)
      and bond_loss(3, 2, Fr(7, 10)) == bond_loss_stopping(3, 2, Fr(7, 10)) == Fr(3483, 10000))
check("bond: printed values 1.4% and 35%", round(float(Fr(2243, 160000)) * 100, 1) == 1.4 and round(float(Fr(3483, 10000)) * 100) == 35)


# ---------- 5. unrecorded failures ----------
def exposure(record, n, H):
    """c0 = 1, r = 0: deals served by an identity that never succeeds when failure k is on record iff record[k]."""
    on = 0
    for k in range(H):
        on += record[k]
        if on == n:
            return k + 1
    return H


def mean_exposure_iid(n, H, pf):
    return sum(pf ** sum(w) * (1 - pf) ** (H - sum(w)) * exposure(w, n, H) for w in product((0, 1), repeat=H))


coin = Fr(exposure((1,) * 10, 2, 10) + exposure((0,) * 10, 2, 10), 2)
check("unrecorded failures: one fair coin for all recordings gives mean exposure 6, above n/pf - 1 + c0 = 4",
      coin == 6 and 2 / Fr(1, 2) - 1 + 1 == 4)
check("unrecorded failures: independent recording stays within n/pf - 1 + c0 (exhaustive, 12 settings)",
      all(mean_exposure_iid(n, 10, pf) <= n / pf for n in (1, 2, 3) for pf in (Fr(1, 4), Fr(1, 2), Fr(3, 4), Fr(1))))
check("bond: visible success 0.95 * 0.9 = 0.855 gives a loss probability of 10.3%",
      round(float(bond_loss(3, 2, Fr(855, 1000))) * 100, 1) == 10.3)

print(f"\n{len(FAILS)} failed" if FAILS else "\nall fixtures passed")
raise SystemExit(1 if FAILS else 0)
