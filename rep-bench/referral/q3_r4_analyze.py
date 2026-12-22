"""Aggregate R4 Q3 raw runs (q3_strict.py with R4 options) into per-config summaries.
Metrics as in core/analyze_q3_strict.py: seeds with the best newcomer in the top 20 by round 40 / 200,
median rounds to the top 20 (censored), mean standing rank of the best newcomer at the horizon, newcomer share of the
intent's selections, matching quality (mean success probability of all matches), regret per selection against the
capacity-capped oracle. Mean and 95% percentile-bootstrap interval over seeds. Aggregates only, no ids.
Usage:
  python -I -B q3_r4_analyze.py summarize OUT.json RAW1.json [RAW2.json ...]
  python -I -B q3_r4_analyze.py select SWEEP_SUMMARY.json WORLD     # prints Q3S_SPEC_POINTS for that world
"""
import json, sys, os
import numpy as np


def ci(x, nb=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    bs = np.random.default_rng(0).choice(x, size=(nb, len(x))).mean(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "n": int(len(x))}


KEY = ("kind", "policy", "hscale", "exit", "prior_fresh", "ts_prior", "spec_lambda", "spec_c")


def summarize(out, raws):
    runs, meta = [], []
    for p in raws:
        d = json.load(open(p)); runs += d["runs"]; meta.append(dict(file=os.path.basename(p), seconds=d["seconds"], nproc=d["nproc"], horizon=d["horizon"]))
    H = str(meta[0]["horizon"])
    groups = {}
    for r in runs:
        k = tuple(r.get(x) for x in KEY)
        if r["policy"] == "thompson" or r["policy"] == "ucb":
            k = k[:6] + (None, None)
        else:
            k = k[:4] + (None, None) + k[6:]
        groups.setdefault(k, []).append(r)
    rows = []
    for k, g in sorted(groups.items(), key=lambda z: tuple(str(v) for v in z[0])):
        nsel = np.array([np.sum(r["n_sel"]) for r in g]); psum = np.array([np.sum(r["p_sum"]) for r in g])
        reg = np.array([np.sum(r["regret"]) for r in g])
        row = dict(zip(KEY, k)); row["n_seeds"] = len(g); row["seeds"] = sorted(r["seed"] for r in g)
        for h in ("40", H):
            hits = [r["ttt_top20"][h] for r in g]
            row["seeds_top20_" + h] = int(sum(x is not None for x in hits))
            med = float(np.median([np.inf if x is None else x for x in hits]))
            row["median_rounds_top20_" + h] = med if np.isfinite(med) else None
        row.update(best_newcomer_rank_end=ci([r["best_rank_end"][H] for r in g]),
                   share_newcomers_in_top20_end=ci([r["share_newcomers_top20_end"] for r in g]),
                   newcomer_share_k=ci([np.sum(r["nc_sel"]) / max(np.sum(r["n_k"]), 1) for r in g]),
                   matching_quality=ci(psum / nsel), regret_per_selection=ci(reg / nsel),
                   cpu_seconds_mean=float(np.mean([r["seconds"] for r in g])))
        rows.append(row)
    json.dump(dict(horizon=int(H), files=meta, rows=rows), open(out, "w"), indent=1)
    for r in rows:
        print(r["kind"], r["policy"], r["hscale"], r["prior_fresh"], r["ts_prior"], r["spec_lambda"], r["spec_c"],
              "top20 by 40/%s:" % H, r["seeds_top20_40"], r["seeds_top20_" + H], "/", r["n_seeds"],
              "nc_share %.3f" % r["newcomer_share_k"]["mean"], "quality %.3f" % r["matching_quality"]["mean"],
              "regret %.3f" % r["regret_per_selection"]["mean"], "rank %.0f" % r["best_newcomer_rank_end"]["mean"])


def select(summary, world):
    """Rule: per policy, the (lambda, c) with the lowest mean regret per selection on the tuning seeds."""
    rows = [r for r in json.load(open(summary))["rows"] if r["kind"] == world]
    pts = []
    for pol in ("spectral_ucb", "spectral_ts"):
        rr = [r for r in rows if r["policy"] == pol]
        b = min(rr, key=lambda r: r["regret_per_selection"]["mean"])
        pts.append(f"{pol}:{b['spec_lambda']:g}:{b['spec_c']:g}")
    print(",".join(pts))


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize(sys.argv[2], sys.argv[3:])
    else:
        select(sys.argv[2], sys.argv[3])
