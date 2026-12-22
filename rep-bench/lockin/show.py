"""Print the headline numbers of results_lockin.json (used to write RESULTS.md)."""
import json, os
r = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_lockin.json")))
def c(d, nd=3):
    return "NA" if d["mean"] is None else f"{d['mean']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"
for w in ("forest", "playground"):
    if w not in r: continue
    print("=====", w, r[w]["label"]); print({k: round(v["mean"], 3) for k, v in r[w].get("entry", {}).items()})
    for sec in ("main", "delay"):
        for row in r[w][sec]:
            for sc in ("k", "all"):
                k = row[sc]
                print(f"[{sec}/{sc}] {row['name']} D={row['delay']} n={row['n_seeds']} | short {row['seeds_shortlisted']} med {row['median_rounds_shortlist']} cens {row['share_censored']:.1f} meanR {c(row['mean_rounds_censored'],1)} rank {row['best_rank_end']['mean']:.0f} | q {c(row['matching_quality'],4)} reg {c(row['regret_per_selection'],4)} ncsel {row['newcomer_selections']['mean']:.0f}")
                print(f"    share20 {c(k['top20_share'])} gini {c(k['gini_end'],4)} distinct {c(k['distinct_end'],0)} of {k['n_elig']['mean']:.0f} perround {k['providers_per_round']['mean']:.1f} turn1 {c(k['turnover_entry_end'])} turn10 {c(k['turnover_r10_end'])} ever20 {k['n_ever_top20']['mean']:.1f}")
                print(f"    sp start {c(k['spearman_true_start'])} end {c(k['spearman_true_end'])} change {c(k['spearman_true_change'])} qtop20 {k['q_top20_entry']['mean']:.3f}->{k['q_top20_end']['mean']:.3f}")
                print(f"    better {c(k['n_better'],0)} never {c(k['n_better_never'],0)} share {c(k['share_better_never'])} qmed {k['q_median_top20_incumbent']['mean']:.3f}")
                print(f"    SL nlog1 {k['n_logged1']['mean']:.0f} nlog5 {k['n_logged5']['mean']:.0f} splog1 {c(k['sp_logged1'])} splog5 {c(k['sp_logged5'])} sptrue_on_log1 {c(k['sp_true_on_logged1'])} bias1 {c(k['bias_sp_logged1'])} bias5 {c(k['bias_sp_logged5'])}")
                print(f"    AUC true {c(k['auc_true'])} log/round {c(k['auc_logged_round'])} logcum {c(k['auc_logged_cum_end'])} biasround {c(k['bias_auc_round'])} biascum {c(k['bias_auc_cum'])} rate_log {k['logged_success_rate']['mean']:.3f} qlog {k['q_mean_logged']['mean']:.3f} qall {k['q_mean_eligible']['mean']:.3f}")
            print("    dq vs standing", c(row.get("quality_minus_standing", dict(mean=None)), 4), "dreg", c(row.get("regret_minus_standing", dict(mean=None)), 4))
            print(f"    all-intents better {row['better_all_intents_sum']['mean']:.0f} never {row['never_better_all_intents_sum']['mean']:.0f}; ncattr share {c(row['nc_attr_share'])}; rounds {row['rounds_shortlist']}")
    for h in r[w]["head"]:
        print(f"[head] {h['policy']} eps {h['eps']} seeds {h['n_seeds']} n/level {h['n_per_level_total']} band {c(h['band_size'],0)} centre {c(h['band_center'])} qsd {h['q_sd_in_group']['mean']:.4f} hist {h['hist_median_before']['mean']:.0f}")
        for rd, v in h["p_top20"].items():
            print(f"    P(top20) round {rd}: " + " | ".join(c(x, 2) for x in v))
        print("    effect end", c(h["effect_max_vs_zero_end"]), "round1", c(h["effect_max_vs_zero_round1"]), "slope/100", c(h["slope_per_100_end"]))
        print("    sel mean", " | ".join(c(x, 0) for x in h["sel_mean"]), "; any", " | ".join(c(x, 2) for x in h["sel_any_share"]))
        print("    rank before", [round(x["mean"]) for x in h["rank_before_treatment_median"]], "after", [round(x["mean"]) for x in h["rank_after_treatment_median"]], "end", [round(x["mean"]) for x in h["rank_end_median"]], "mass", [round(x["mean"], 2) for x in h["mass_mean"]])
        print("    counts round1", h["count_top20_round1"], "end", h["count_top20_end"])
print(r.get("runtime"))
