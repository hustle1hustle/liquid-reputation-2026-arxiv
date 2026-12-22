"""Part 3(a)(ii) (SYNTHETIC): overlapping cohorts and identifiability by differencing.
N agents, cohorts of size k. Family = a random partition into floor(N/k) cohorts (sizes k or k+1) plus random
size-k cohorts until J cohorts. Agent i is identifiable when e_i lies in the row space of the incidence matrix H.
Also the reconstruction error of the least-norm estimate mu_hat = Abar^+ ybar from T noisy releases under the
background model (each release: a cohort drawn uniformly, value = mean over its members of fresh Bernoulli(mu_i)).
Run: OMP_NUM_THREADS=2 python -I part3a_identifiability.py"""
import json, time, numpy as np
t0 = time.time(); SEEDS = range(20); TS = [1000, 10000, 100000]; JF = [None, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
out = {"label": "SYNTHETIC", "seeds": len(SEEDS), "J_grid": "partition (J = floor(N/k)), then J = f N for f in " + str(JF[1:]),
       "prior_rmse_reference": round(float(np.sqrt(1 / 12)), 4), "results": {}}
for N in (30, 100, 300):
    for k in (3, 5, 10):
        J0 = N // k
        for f in JF:
            J = J0 if f is None else int(round(f * N))
            if f is not None and J <= J0: continue
            acc = {"ident": [], "rank": [], "min_unident_atom": [], **{f"rmse_T={T}": [] for T in TS}, **{f"rmse_ident_T={T}": [] for T in TS}}
            for s in SEEDS:
                rng = np.random.default_rng([11, N, k, J, s]); perm = rng.permutation(N)
                fam = [c.tolist() for c in np.array_split(perm, J0)] + [rng.choice(N, k, replace=False).tolist() for _ in range(J - J0)]
                Hm = np.zeros((J, N)); A = np.zeros((J, N))
                for r, c in enumerate(fam): Hm[r, c] = 1; A[r, c] = 1 / len(c)
                Pinv = np.linalg.pinv(A); P = Pinv @ A; ident = np.linalg.norm(np.eye(N) - P, axis=1) < 1e-7
                acc["ident"].append(float(ident.mean())); acc["rank"].append(int(np.linalg.matrix_rank(Hm)))
                mu = rng.random(N); sizes = Hm.sum(1)
                for T in TS:
                    cnt = rng.multinomial(T, np.ones(J) / J); ybar = np.full(J, np.nan)
                    tot = np.array([rng.binomial(cnt[j], mu[fam[j]]).sum() if cnt[j] else 0 for j in range(J)])
                    seen = cnt > 0; ybar = tot[seen] / (cnt[seen] * sizes[seen])
                    est = np.linalg.pinv(A[seen]) @ ybar; err = est - mu
                    acc[f"rmse_T={T}"].append(float(np.sqrt((err ** 2).mean())))
                    if ident.any(): acc[f"rmse_ident_T={T}"].append(float(np.sqrt((err[ident] ** 2).mean())))
            row = {"J": J, "J_over_N": round(J / N, 3), "frac_identifiable": round(float(np.mean(acc["ident"])), 4),
                   "frac_identifiable_q025_q975": [round(float(x), 4) for x in np.quantile(acc["ident"], [.025, .975])],
                   "share_of_seeds_all_identifiable": round(float(np.mean(np.array(acc["ident"]) == 1)), 3), "rank_mean": round(float(np.mean(acc["rank"])), 1)}
            for T in TS:
                v = acc[f"rmse_T={T}"]; row[f"rmse_all_T={T}"] = {"mean": round(float(np.mean(v)), 4), "q025": round(float(np.quantile(v, .025)), 4), "q975": round(float(np.quantile(v, .975)), 4)}
                v = acc[f"rmse_ident_T={T}"]; row[f"rmse_identifiable_agents_T={T}"] = round(float(np.mean(v)), 4) if v else None
            out["results"][f"N={N},k={k},J={'partition' if f is None else f}"] = row
            print(N, k, row["J"], row["frac_identifiable"], row["rank_mean"], row["rmse_all_T=10000"]["mean"], row["rmse_identifiable_agents_T=10000"], flush=True)
out["runtime_s"] = round(time.time() - t0, 1); json.dump(out, open("results_part3a_identifiability.json", "w"), indent=1)
