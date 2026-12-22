"""Exp 4 (OP3, SYNTHETIC): bandit with cohort-only feedback. K arms, means mu ~ U[0,1] per seed. A declared
family of cohorts (size >= k). Each round the learner pulls arm a; the environment picks a cohort C uniformly
among declared cohorts containing a and releases y = mean_{j in C} Bernoulli(mu_j) (fresh draws), never the
individual reward. Regret = pseudo-regret on the pulled arm. Cohort mean operator A (rows 1/|C| on C).
Identifiable <=> rank(A) = K. Arm i is EXPOSED (differencing-unsafe) if e_i lies in rowspace(A), i.e. mu_i is
a fixed linear combination of released cohort means; a family is differencing-safe if no arm is exposed.
Learners: ETC (round-robin explore m = ceil((T/K)^(2/3)) pulls per arm, then commit to argmax of the
count-weighted least-squares (min-norm) estimate), eps-greedy (eps_t = min(1,(K/t)^(1/3)), estimate refreshed
every 100 rounds), and a reference ETC with individual feedback."""
import os, json, time, numpy as np
t0 = time.time(); K = 30; SEEDS = range(int(os.environ.get("COHORT_SEEDS", 20)));   # the paper uses 20 seeds
TS = [1000, 3000, 10000, 30000, 100000]; BLK = 100

def families(k, rng):
    blocks = [list(range(i, i + k)) for i in range(0, K, k)]
    sliding = [[(i + j) % K for j in range(k)] for i in range(K)]
    while True:
        rnd = [sorted(rng.choice(K, k, replace=False).tolist()) for _ in range(2 * K)]
        if np.linalg.matrix_rank(op(rnd)) == K and all(any(i in c for c in rnd) for i in range(K)): break
    return {"disjoint_blocks": blocks, "sliding_cyclic": sliding, "random_2K": rnd}

def op(fam):
    A = np.zeros((len(fam), K))
    for r, c in enumerate(fam): A[r, c] = 1 / len(c)
    return A

def audit(fam):
    A = op(fam); rk = int(np.linalg.matrix_rank(A)); P = np.linalg.pinv(A) @ A
    exposed = int(sum(np.linalg.norm(np.eye(K)[i] - P[i]) < 1e-8 for i in range(K)))
    return {"cohorts": len(fam), "min_size": min(map(len, fam)), "rank": rk, "identifiable": rk == K,
            "exposed_arms": exposed, "differencing_safe": exposed == 0}

class Env:
    def __init__(s, fam, mu, rng):
        s.fam = fam; s.mu = mu; s.rng = rng; s.A = op(fam)
        s.cont = [[r for r, c in enumerate(fam) if i in c] for i in range(K)]
    def pull(s, arms):  # vectorized over a batch of pulls; returns cohort ids and released means
        cid = np.array([s.cont[a][s.rng.integers(len(s.cont[a]))] for a in arms])
        y = np.array([(s.rng.random(len(s.fam[c])) < s.mu[s.fam[c]]).mean() for c in cid])
        return cid, y

def estimate(A, sums, cnts, rng):
    m = cnts > 0
    if not m.any(): return rng.random(K)
    w = np.sqrt(cnts[m]); est = np.linalg.lstsq(A[m] * w[:, None], (sums[m] / cnts[m]) * w, rcond=None)[0]
    return est + 1e-9 * rng.random(K)

def etc(env, T, rng, individual=False):
    mu = env.mu; gap = mu.max() - mu; mper = int(np.ceil((T / K) ** (2 / 3))); N0 = min(T, K * mper)
    arms = np.arange(N0) % K
    if individual:
        r = rng.random(N0) < mu[arms]; est = np.bincount(arms, r, K) / np.maximum(np.bincount(arms, minlength=K), 1) + 1e-9 * rng.random(K)
    else:
        cid, y = env.pull(arms); M = len(env.fam)
        est = estimate(env.A, np.bincount(cid, y, M), np.bincount(cid, minlength=M).astype(float), rng)
    return float(gap[arms].sum() + (T - N0) * gap[int(np.argmax(est))])

def eps_greedy(env, T, rng):
    mu = env.mu; gap = mu.max() - mu; M = len(env.fam); sums = np.zeros(M); cnts = np.zeros(M); reg = 0.0; t = 0
    while t < T:
        b = min(BLK, T - t); est = estimate(env.A, sums, cnts, rng); greedy = int(np.argmax(est))
        tt = np.arange(t + 1, t + b + 1); eps = np.minimum(1, (K / tt) ** (1 / 3))
        arms = np.where(rng.random(b) < eps, rng.integers(0, K, b), greedy)
        cid, y = env.pull(arms); sums += np.bincount(cid, y, M); cnts += np.bincount(cid, minlength=M); reg += gap[arms].sum(); t += b
    return float(reg)

out = {"label": "SYNTHETIC OP3 cohort-feedback simulator", "K": K, "seeds": len(SEEDS), "horizons": TS,
       "explore_per_arm": "ceil((T/K)^(2/3))", "eps_schedule": "min(1,(K/t)^(1/3))", "refresh_every": BLK, "results": {}}
for k in (3, 5):
    fams0 = families(k, np.random.default_rng(42))
    for fname, fam in fams0.items():
        key = f"k={k},{fname}"; res = {"audit": audit(fam)}
        for lname in ("ETC_cohort", "epsgreedy_cohort", "ETC_individual_reference"):
            per_T = {}
            for T in TS:
                regs = []
                for s in SEEDS:
                    rng = np.random.default_rng(s * 1_000_003 + T); mu = np.random.default_rng(s).random(K)
                    env = Env(fam, mu, rng)
                    regs.append(etc(env, T, rng) if lname == "ETC_cohort" else eps_greedy(env, T, rng) if lname == "epsgreedy_cohort" else etc(env, T, rng, True))
                regs = np.array(regs); lo, hi = np.quantile(regs, [.025, .975])
                per_T[str(T)] = {"mean": round(float(regs.mean()), 1), "ci95_lo": round(float(lo), 1), "ci95_hi": round(float(hi), 1),
                                 "mean_over_T": round(float(regs.mean() / T), 4)}
            x = np.log(TS); yv = np.log([per_T[str(T)]["mean"] for T in TS])
            x3 = np.log([1000, 10000, 100000]); y3 = np.log([per_T[str(T)]["mean"] for T in (1000, 10000, 100000)])
            per_T["loglog_slope_5pts"] = round(float(np.polyfit(x, yv, 1)[0]), 3)
            per_T["loglog_slope_1e3_1e4_1e5"] = round(float(np.polyfit(x3, y3, 1)[0]), 3)
            per_T["loglog_slope_1e4_1e5"] = round(float((y3[2] - y3[1]) / (x3[2] - x3[1])), 3)
            res[lname] = per_T
        out["results"][key] = res
        print(key, res["audit"], {l: res[l]["loglog_slope_5pts"] for l in ("ETC_cohort", "epsgreedy_cohort", "ETC_individual_reference")})
out["runtime_s"] = round(time.time() - t0, 1)
json.dump(out, open("exp4_op3_cohort_sim.json", "w"), indent=1)
