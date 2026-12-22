"""Render the tables of RESULTS.md from the JSON files (every number comes from JSON). Prints markdown."""
import json, os
J = lambda f: json.load(open(f))
def ci(x, nd=1): return f"{x['mean']:.{nd}f} [{x['ci95_lo']:.{nd}f}, {x['ci95_hi']:.{nd}f}]"
out = []
e1 = J("exp1_smoothness.json")
out.append("### Table 1. Rayleigh ratio f'Lf/f'f of payment (lower = smoother), 500 within-bin permutations\n")
out.append("| graph | missing handling | n | edges | mean f | observed | null | null mean | null 5% | null 95% | z | p (one-sided) |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
for g in ("largest_tree", "pooled_tree"):
    for mh in ("observed_induced", "impute0"):
        r = e1[g][mh]
        for k, v in r.items():
            if k.startswith("null_"):
                out.append(f"| {g} | {mh} | {r['n']} | {r['edges']} | {r['mean_f']} | {r['observed']} | {k[5:]} ({v['bins']} bins) | {v['mean']} | {v['q05']} | {v['q95']} | {v['z']} | {v['p_one_sided_smoother']:.4f} |")
out.append(f"\nInduced subgraph of observed nodes has {e1['observed_induced_components']['largest_tree']} components (largest tree) and {e1['observed_induced_components']['pooled_tree']} (pooled tree). Runtime {e1['runtime_s']} s.\n")

def btab(title, res, algs=None, T_keys=("500", "2000", "10000")):
    out.append(f"### {title}\n")
    out.append("| algorithm | " + " | ".join(f"regret T={T}" for T in T_keys) + " | " + " | ".join(f"paying share T={T}" for T in T_keys) + " | distinct arms T=" + T_keys[-1] + " |")
    out.append("|---|" + "---|" * (2 * len(T_keys) + 1))
    for a, d in res.items():
        if algs and a not in algs: continue
        out.append(f"| {a} | " + " | ".join(ci(d[T]["regret"]) for T in T_keys) + " | " + " | ".join(ci(d[T]["frac_paying"], 3) for T in T_keys) + f" | {d[T_keys[-1]]['distinct_arms']['mean']:.0f} |")
    out.append("")
tu = J("exp2_tune.json")
out.append("### Table 2a. kappa tuning (T=2000, seeds 1000-1002, mean regret by kappa)\n")
out.append("| graph | algorithm | " + " | ".join(str(k) for k in tu["grid"]) + " | chosen |\n|---|---|" + "---|" * (len(tu["grid"]) + 1))
for g in ("pooled", "large"):
    for a, v in tu[g].items():
        out.append(f"| {g} | {a} | " + " | ".join(str(v["mean_regret_by_kappa"][str(k)]) for k in tu["grid"]) + f" | {v['best_kappa']} |")
out.append(f"\nTuning runtime {tu['runtime_s']} s. Width: {tu['width']}. Tie-break: {tu['tie_break']}.\n")
p = J("exp2_pooled.json")
out.append(f"Pooled env: {p['env']}. d used (min(k, truncated eff. dim at T, lam=1)): {p['d_used']}. Runtime {p['runtime_s']} s.\n")
btab("Table 2b. Pooled tree, 20 seeds, mean [2.5%, 97.5%] over seeds", p["results"])
for kk in (200, 500):
    f = f"exp2_large_k{kk}.json"
    if os.path.exists(f):
        L = J(f); out.append(f"Large tree k={kk} env: {L['env']}. kappa: {L['kappa']}. d used: {L['d_used']}. Runtime {L['runtime_s']} s.\n")
        btab(f"Table 2c. Largest (unpooled) tree, eigsh k={kk}, 20 seeds", L["results"])
if os.path.exists("exp2_controls.json"):
    c = J("exp2_controls.json")
    out.append(f"Controls: gte_100 env {c['env_gte100']}; first pull of SpectralUCB (deterministic, max prior variance arm): {c['first_pull_SpectralUCB']}. Runtime {c['runtime_s']} s.\n")
    btab("Table 2d. Control (a): target fees gte_100, pooled tree", c["results"]["gte100"])
    btab("Table 2e. Control (b): paid rates permuted within degree bins (no graph smoothness), pooled tree", c["results"]["degperm"])
if os.path.exists("exp2_sybil.json"):
    s = J("exp2_sybil.json"); out.append(f"Sybil construction: {s['construction']} Runtime {s['runtime_s']} s.\n")
    out.append("### Table 2f. Sybil injection on the pooled tree: regret mean [95%] and sybil share of pulls, T=2000 and T=10000\n")
    out.append("| config | algorithm | regret T=2000 | regret T=10000 | Δregret vs clean T=10000 | sybil share T=10000 | paying share T=10000 |\n|---|---|---|---|---|---|---|")
    for cfg, d in s["configs"].items():
        for a, r in d.items():
            base = p["results"][a]["10000"]["regret"]["mean"]
            out.append(f"| {cfg} | {a} | {ci(r['2000']['regret'])} | {ci(r['10000']['regret'])} | {r['10000']['regret']['mean'] - base:+.1f} | {r['10000']['frac_sybil']['mean']:.3f} | {r['10000']['frac_paying']['mean']:.3f} |")
    out.append("")
e3 = J("exp3_kernel_effdim.json")
out.append(f"### Table 3a. Kernel effective dimension d_K = tr(K(K+lam I)^-1), sibling-pooled forest {e3['pooled_forest']}\n")
out.append("| kernel, lam | sum over components | largest tree | singletons total | mean per other component |\n|---|---|---|---|---|")
for k, v in e3["d_K"].items():
    out.append(f"| {k} | {v['sum_over_components']} | {v['largest_tree']} | {v['singletons_total']} | {v['per_component_mean_excluding_largest']} |")
out.append("\n### Table 3b. Panel spectral (Valko) effective dimension at the same lam (effdim.json)\n")
out.append("| graph | " + " | ".join(e3["panel_spectral_d_valko"]["forest_all_sibling_pooled"].keys()) + " |\n|---|" + "---|" * 8)
for g, v in e3["panel_spectral_d_valko"].items():
    out.append(f"| {g} | " + " | ".join(str(x) for x in v.values()) + " |")
ob = e3["obstruction_lemma"]; i, ii = ob["(i)_zero_eigs_equal_components"], ob["(ii)_faria_largest_tree"]
out.append(f"\n### Table 3c. Obstruction-lemma facts\n\n| fact | value |\n|---|---|")
out.append(f"| (i) zero eigenvalues of pooled forest / components | {i['pooled_forest_zero_eigs']} / {i['pooled_forest_components']} (holds: {i['holds']}) |")
for k in ("n", "pendant_vertices_p", "quasi_pendant_q", "p_minus_q", "sum_over_parents_leafkids_minus_1", "mult_eig_1_sylvester_inertia_exact", "faria_lower_bound_holds", "excess_over_bound", "pooled_largest_tree_mult_eig_1_dense"):
    out.append(f"| (ii) largest tree: {k} | {ii[k]} |")
out.append(f"\nRuntime {e3['runtime_s']} s.\n")
e4 = J("exp4_op3_cohort_sim.json")
out.append(f"### Table 4a. OP3 cohort families (K={e4['K']})\n\n| family | cohorts | min size | rank | identifiable | exposed arms | differencing-safe |\n|---|---|---|---|---|---|---|")
for k, v in e4["results"].items():
    a = v["audit"]; out.append(f"| {k} | {a['cohorts']} | {a['min_size']} | {a['rank']} | {a['identifiable']} | {a['exposed_arms']} | {a['differencing_safe']} |")
out.append(f"\n### Table 4b. OP3 regret, {e4['seeds']} seeds, mean [2.5%, 97.5%], and log-log slopes\n")
out.append("| family | learner | T=1e3 | T=1e4 | T=1e5 | regret/T at 1e5 | slope (5 pts) | slope 1e3-1e5 (3 pts) | slope 1e4-1e5 |\n|---|---|---|---|---|---|---|---|---|")
for k, v in e4["results"].items():
    for l in ("ETC_cohort", "epsgreedy_cohort", "ETC_individual_reference"):
        r = v[l]; out.append(f"| {k} | {l} | {ci(r['1000'])} | {ci(r['10000'])} | {ci(r['100000'])} | {r['100000']['mean_over_T']} | {r['loglog_slope_5pts']} | {r['loglog_slope_1e3_1e4_1e5']} | {r['loglog_slope_1e4_1e5']} |")
out.append(f"\nRuntime {e4['runtime_s']} s. Horizons {e4['horizons']}; explore per arm {e4['explore_per_arm']}; eps {e4['eps_schedule']}.\n")
print("\n".join(out))
