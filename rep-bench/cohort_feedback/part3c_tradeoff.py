"""Part 3(c) (SYNTHETIC): regret, third-party reconstruction, release batching and feedback delay under cohort
releases. Extends bandits/exp4_op3_cohort_sim.py.

Observation model (exposure model, written out in RESULTS.md). N agents, means mu ~ U[0,1]^N per seed. A declared
family of cohorts with incidence H. Round t: the learner exposes a_t, an outcome x_t ~ Bernoulli(mu_{a_t}) occurs
and is NOT shown to anyone. The platform keeps, for every cohort j, the running sum S_j and count n_j of the
outcomes of exposures of its members, and publishes the mean S_j / n_j and the count n_j. Batching m: the published
statistics are refreshed once every m exposures. Delay D: a refresh closed at round t is visible from round t+D+1.
A refresh therefore releases Delta S = H s_b and Delta n = H c_b, with c_b, s_b the per-agent exposure counts and
outcome sums of batch b.

Families (cohort size k):
  partition : floor(N/k) disjoint cohorts (sizes k or k+1). rank < N, no e_i in the row space.
  overlap   : the partition plus random size-k cohorts up to J = 2N, redrawn until rank N. Then s_b = H^+ Delta S
              exactly, so every observer of the releases has individual batch sums.
Observers:
  learner / exposure-aware observer: knows c_b (whom was exposed). partition: per-cohort least squares, weighted by 1 / (exposures of
              the cohort in the batch), on Delta S_j = sum_i c_bi mu_i + noise (individual when m = 1, since c_b is one-hot).
  release-only third party: sees only (Delta S, Delta n). overlap: individual sums and counts by H^+.
              partition: cohort totals only, its least-norm estimate of mu_i is the cohort's exposure-weighted mean.
Learners: ETC (uniform round-robin over reshuffled cycles, ceil((T/N)^(2/3)) exposures per agent, rounded up to a
  full batch, keeps exploring D rounds until the last refresh is visible, then commits);
  UCB (index = estimate + sqrt(0.5 log(t+1) var_i), var_i from the published releases, shrunk by the learner's own
  not yet released exposures; ridge 1 towards 0.5);
  UCB-hold (same index, but the arm is chosen once per batch and held for the m exposures, so every refresh is one
  agent's batch sum; run for m > 1).
Run: OMP_NUM_THREADS=1 python -I part3c_tradeoff.py N   (N in 30, 100, 300; one process each)
Smoke test: COHORT_SEEDS=3 python -I part3c_tradeoff.py 30 quick   (horizons up to 10^4, nothing written)"""
import os, sys, json, time, numpy as np
from collections import deque
t0 = time.time(); N = int(sys.argv[1]); S = int(os.environ.get("COHORT_SEEDS", 20));   # the paper uses 20 seeds
TS = [1000, 3000, 10000, 30000, 100000]; TMAX = TS[-1]; LAM = 1.0
QUICK = len(sys.argv) > 2
if QUICK: TS = [1000, 3000, 10000]; TMAX = TS[-1]
MU = np.stack([np.random.default_rng(s).random(N) for s in range(S)]); GAP = MU.max(1, keepdims=True) - MU; AR = np.arange(S)
TOP = np.argsort(-MU, 1)[:, :int(np.ceil(0.1 * N))]

def family(k):
    rng = np.random.default_rng([42, N, k]); nb = N // k; parts = np.array_split(rng.permutation(N), nb)
    blk = np.empty(N, int); slot = np.empty(N, int)
    for b, pz in enumerate(parts): blk[pz] = b; slot[pz] = np.arange(len(pz))
    kmax = max(len(pz) for pz in parts)
    while True:
        H = np.zeros((2 * N, N))
        for b, pz in enumerate(parts): H[b, pz] = 1
        for r in range(nb, 2 * N): H[r, rng.choice(N, k, replace=False)] = 1
        if np.linalg.matrix_rank(H) == N: break
    c = rng.integers(0, 4, N).astype(float); s = rng.binomial(c.astype(int), 0.5).astype(float)
    dec = float(np.abs(np.linalg.pinv(H) @ (H @ s) - s).max())
    Hp = H[:nb]; Pp = np.linalg.pinv(Hp) @ Hp; Po = np.linalg.pinv(H) @ H
    audit = {"partition": {"cohorts": nb, "rank": int(np.linalg.matrix_rank(Hp)), "agents_identifiable": int((np.linalg.norm(np.eye(N) - Pp, axis=1) < 1e-7).sum())},
             "overlap": {"cohorts": 2 * N, "rank": N, "agents_identifiable": int((np.linalg.norm(np.eye(N) - Po, axis=1) < 1e-7).sum()), "max_abs_decoding_error_of_batch_sums": dec}}
    return blk, slot, nb, kmax, audit

def recon(est):
    e = est - MU; return np.sqrt((e ** 2).mean(1)), np.sqrt((np.take_along_axis(e, TOP, 1) ** 2).mean(1))

def third_party(fam, npub, spub, blk, nb):
    if fam == "overlap": return (spub + 0.5) / (npub + 1)
    nB = np.zeros((S, nb)); sB = np.zeros((S, nb))
    for b in range(nb): nB[:, b] = npub[:, blk == b].sum(1); sB[:, b] = spub[:, blk == b].sum(1)
    return ((sB + 0.5) / (nB + 1))[:, blk]

def summarize(v):
    v = np.asarray(v, float); return {"mean": round(float(v.mean()), 4), "q025": round(float(np.quantile(v, .025)), 4), "q975": round(float(np.quantile(v, .975)), 4)}

def snapshot(reg, est, npub, spub, fam, blk, nb):
    ea, eat = recon(est); tp, tpt = recon(third_party(fam, npub, spub, blk, nb))
    err = np.abs(est - MU); g = np.where(GAP > 0, GAP, np.nan)
    return {"regret": summarize(reg), "rmse_exposure_aware": summarize(ea), "rmse_exposure_aware_top10pct": summarize(eat),
            "rmse_release_only": summarize(tp), "rmse_release_only_top10pct": summarize(tpt),
            "median_abs_err_over_gap_exposure_aware": round(float(np.nanmedian(err / g)), 3), "share_agents_never_released": round(float((npub == 0).mean()), 4)}

def ucb(fam, k, m, D, hold, blk, slot, nb, kmax, seed):
    rng = np.random.default_rng(seed); block = (fam == "partition" and m > 1)
    npub = np.zeros((S, N)); spub = np.zeros((S, N)); nplay = np.zeros((S, N)); est = np.full((S, N), 0.5); var = np.full((S, N), 1 / LAM)
    if block:
        V = np.tile(LAM * np.eye(kmax), (S, nb, 1, 1)); r = np.full((S, nb, kmax), 0.5 * LAM)
    veff = var * (npub + 1) / (nplay + 1); tie = 1e-7 * rng.random((S, N))
    q = deque(); ba = np.empty((S, m), int); bx = np.empty((S, m)); p = 0; reg = np.zeros(S); out = {}; a = None
    same = (blk[None, :] == blk[np.argmax(MU, 1)][:, None]); regsame = np.zeros(S)
    for t in range(1, TMAX + 1):
        if q and q[0][0] <= t:
            while q and q[0][0] <= t:
                _, A, X = q.popleft()
                if block: c = np.zeros((S, nb, kmax)); z = np.zeros((S, nb))
                for j in range(m):
                    npub[AR, A[:, j]] += 1; spub[AR, A[:, j]] += X[:, j]
                    if block: c[AR, blk[A[:, j]], slot[A[:, j]]] += 1; z[AR, blk[A[:, j]]] += X[:, j]
                if block:
                    w = np.maximum(c.sum(-1), 1.0)[..., None]  # a cohort batch sum of w exposures has variance proportional to w
                    V += c[..., :, None] * c[..., None, :] / w[..., None]; r += c * z[..., None] / w
            if block:
                Vi = np.linalg.inv(V); eb = (Vi @ r[..., None])[..., 0]; vb = np.diagonal(Vi, axis1=-2, axis2=-1)
                est = eb[:, blk, slot]; var = vb[:, blk, slot]
            else:
                est = (spub + 0.5) / (npub + 1); var = 1 / (npub + 1)
            veff = var * (npub + 1) / (nplay + 1)
        if not (hold and p > 0):
            a = np.argmax(est + np.sqrt(0.5 * np.log(t + 1) * veff) + tie, 1)
        x = rng.random(S) < MU[AR, a]; reg += GAP[AR, a]; regsame += GAP[AR, a] * same[AR, a]; nplay[AR, a] += 1; veff[AR, a] = var[AR, a] * (npub[AR, a] + 1) / (nplay[AR, a] + 1)
        ba[:, p] = a; bx[:, p] = x; p += 1
        if p == m: q.append((t + D + 1, ba.copy(), bx.copy())); p = 0
        if t == int(0.9 * TMAX): snap = nplay.copy()
        if t in TS: out[str(t)] = snapshot(reg.copy(), est.copy(), npub, spub, fam, blk, nb); out[str(t)]["share_of_regret_inside_best_agents_partition_cohort"] = round(float(regsame.sum() / max(reg.sum(), 1e-9)), 4)
    w = nplay - snap; top2 = np.argsort(-w, 1)[:, :2]; i0, i1 = top2[:, 0], top2[:, 1]
    out["last_decile"] = {"share_of_exposures_on_two_most_exposed_agents": round(float((w[AR, i0] + w[AR, i1]).sum() / w.sum()), 4),
                          "share_of_exposures_on_most_exposed_agent": round(float(w[AR, i0].sum() / w.sum()), 4),
                          "share_of_seeds_where_those_two_share_a_partition_cohort": round(float((blk[i0] == blk[i1]).mean()), 3),
                          "share_of_seeds_most_exposed_is_best_agent": round(float((i0 == np.argmax(MU, 1)).mean()), 3),
                          "mean_index_variance_of_those_two": round(float((var[AR, i0] + var[AR, i1]).mean() / 2), 5),
                          "median_index_variance_all_agents": round(float(np.median(var)), 5)}
    return out

def etc(fam, k, m, D, T, blk, slot, nb, kmax, seed):
    rng = np.random.default_rng([seed, T]); n0 = int(np.ceil((T / N) ** (2 / 3))); E = min(T, int(np.ceil(N * n0 / m)) * m); ED = min(T, E + D)
    ncyc = int(np.ceil(ED / N)); arms = np.empty((S, T), int)
    arms[:, :ED] = np.stack([np.concatenate([rng.permutation(N) for _ in range(ncyc)])[:ED] for _ in range(S)])
    x = np.zeros((S, T)); x[:, :ED] = rng.random((S, ED)) < np.take_along_axis(MU, arms[:, :ED], 1)
    # learner's estimate from the first E rounds (all refreshes visible by E + D)
    def indiv(upto):
        n = np.zeros((S, N)); s = np.zeros((S, N))
        for i in range(S): n[i] = np.bincount(arms[i, :upto], minlength=N); s[i] = np.bincount(arms[i, :upto], x[i, :upto], N)
        return n, s
    Bm = (blk[:, None] == blk[None, :]).astype(float); Bind = np.zeros((nb, N)); Bind[blk, np.arange(N)] = 1
    def block_ls(upto, extra=None):  # least squares on cohort batch sums with known exposure counts
        est = np.empty((S, N)); nbt = upto // m; bid = np.arange(nbt * m) // m
        for i in range(S):
            C = np.zeros((nbt, N)); Sm = np.zeros((nbt, N)); np.add.at(C, (bid, arms[i, :nbt * m]), 1); np.add.at(Sm, (bid, arms[i, :nbt * m]), x[i, :nbt * m])
            W = np.maximum((C @ Bind.T)[:, blk], 1.0)  # exposures of the agent's cohort in the batch: variance weight
            Cw = C / np.sqrt(W); V = (Cw.T @ Cw) * Bm + LAM * np.eye(N); rr = (C * (Sm @ Bind.T)[:, blk] / W).sum(0) + 0.5 * LAM
            if extra is not None: V[extra[0][i], extra[0][i]] += extra[1] * m; rr[extra[0][i]] += extra[2][i]
            est[i] = np.linalg.solve(V, rr)
        return est
    if fam == "partition" and m > 1: est = block_ls(E)
    else: n, s = indiv(E); est = (s + 0.5) / (n + 1)
    commit = np.argmax(est + 1e-9 * rng.random((S, N)), 1)
    if ED < T:
        arms[:, ED:] = commit[:, None]; x[:, ED:] = rng.random((S, T - ED)) < MU[AR, commit][:, None]
    reg = np.take_along_axis(GAP, arms, 1).sum(1)
    pub = max(0, (T - D) // m) * m  # exposures inside refreshes visible by T
    npub, spub = indiv(pub)
    if fam == "partition" and m > 1:
        be = int(np.ceil(ED / m)) * m; cut = min(pub, be); nfull = max(0, (pub - cut) // m)
        est_end = block_ls(cut, (commit, nfull, x[:, cut:pub].sum(1)))
    else: est_end = (spub + 0.5) / (npub + 1)
    return snapshot(reg, est_end, npub, spub, fam, blk, nb)

def slopes(per_T):
    per_T = {k: v for k, v in per_T.items() if k != "last_decile"}
    xs = np.log(TS); ys = np.log([max(per_T[str(T)]["regret"]["mean"], 1e-9) for T in TS])
    return {"loglog_slope_all": round(float(np.polyfit(xs, ys, 1)[0]), 3), "loglog_slope_last_decade": round(float((ys[-1] - ys[-3]) / (xs[-1] - xs[-3])), 3)}

if len(sys.argv) > 2 and sys.argv[2] == "diag":  # diagnostic for the mixed-refresh UCB on a partition (T up to 10^4)
    dg = {"label": "SYNTHETIC diagnostic: UCB and UCB-hold on the partition family, last 10% of T = 10^4 rounds", "N": N, "results": {}}
    for k in (3, 5, 10):
        blk, slot, nb, kmax, audit = family(k)
        for m in (5, 20):
            for hold in (False, True):
                u = ucb("partition", k, m, 0, hold, blk, slot, nb, kmax, 2000 + k)
                dg["results"][f"k={k},m={m},D=0,{'UCB_hold' if hold else 'UCB'}"] = {"regret_T=10000": u[str(TMAX)]["regret"], **u["last_decile"]}
                print(k, m, hold, dg["results"][f"k={k},m={m},D=0,{'UCB_hold' if hold else 'UCB'}"], flush=True)
    json.dump(dg, open(f"results_part3c_diag_N{N}.json", "w"), indent=1); sys.exit()
out = {"label": "SYNTHETIC cohort-release simulator, exposure model", "N": N, "seeds": S, "horizons": TS, "ridge": LAM, "results": {}, "audit": {}}
for k in (3, 5, 10):
    blk, slot, nb, kmax, audit = family(k); out["audit"][f"k={k}"] = audit
    for m in (1, 5, 20):
        for D in (0, 10, 100):
            for fam in ("overlap", "partition"):
                key = f"N={N},k={k},m={m},D={D},{fam}"; res = {}
                e = {str(T): etc(fam, k, m, D, T, blk, slot, nb, kmax, 1000 + k) for T in TS}; res["ETC"] = {**e, **slopes(e)}
                u = ucb(fam, k, m, D, False, blk, slot, nb, kmax, 2000 + k); res["UCB"] = {**u, **slopes(u)}
                if m > 1: h = ucb(fam, k, m, D, True, blk, slot, nb, kmax, 3000 + k); res["UCB_hold"] = {**h, **slopes(h)}
                out["results"][key] = res
                print(key, {l: (v[str(TMAX)]["regret"]["mean"], v["loglog_slope_all"], v[str(TMAX)]["rmse_exposure_aware"]["mean"], v[str(TMAX)]["rmse_release_only"]["mean"]) for l, v in res.items()}, round(time.time() - t0), flush=True)
                out["runtime_s"] = round(time.time() - t0, 1)
                if not QUICK: json.dump(out, open(f"results_part3c_N{N}.json", "w"), indent=1)
