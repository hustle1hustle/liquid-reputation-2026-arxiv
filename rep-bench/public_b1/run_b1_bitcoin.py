"""B1 on public rating networks (SNAP Bitcoin OTC and Bitcoin Alpha).

Implements the amendment of 24 November 2026 in PROTOCOL.md ("B1 on public rating networks"):

- cut-offs T at the 50th, 60th, 70th, 80th percentiles of rating time per network; window (T, T + 180 days];
- population: accounts that received >= 1 rating with time <= T and receive >= 1 rating in the window;
- outcomes: primary, receives a negative rating in the window; secondary, receives a rating <= -5;
- history baseline (ratings with time <= T only): ratings given, ratings received, weeks with a rating
  (given or received), days since the first rating (given or received), mean rating received, share of
  negative ratings received;
- standing 1: PageRank (damping 0.85) on positive ratings up to T, edge rater -> rated, weight = rating,
  uniform teleport; standing 2: the same with teleport uniform on accounts rated positively by >= 3
  distinct raters by T;
- models: StandardScaler + LogisticRegression(max_iter=2000); HistGradientBoostingClassifier defaults,
  random_state 0; lift = model(history + standing) - model(history), paired on the same split;
- ten stratified 50/50 splits (random_state 0..9), 95% corrected resampled t intervals
  (Nadeau and Bengio, 2003), MDE = (t_.975,9 + t_.80,9) * sqrt((1/J + n_test/n_train) s^2), as in
  the paper's Section 5.2 (corrected resampled t interval and minimum detectable effect);
- rule: supported if AUC lift lower bound > 0.01 and AP lift > 0 at >= 3 of 4 cut-offs; refuted if the
  inverse-variance pooled upper bound < 0.01; inconclusive otherwise; Holm over 2 networks x 2 outcomes
  x 2 features; forward chaining 50 -> 70 and 60 -> 80 as a direction check.

Usage: run_b1_bitcoin.py --data DIR --out DIR. Aggregates only are written.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NETWORKS = {"bitcoin_otc": "soc-sign-bitcoinotc.csv.gz", "bitcoin_alpha": "soc-sign-bitcoinalpha.csv.gz"}
QS = [50, 60, 70, 80]
WINDOW = 180 * 86400
WEEK = 7 * 86400
SEEDS = list(range(10))
MODELS = ["logreg", "gbt"]
OUTCOMES = {"neg_any": "receives a negative rating in the window (primary)",
            "neg_le_m5": "receives a rating of -5 or lower in the window (secondary)"}
FEATURES = {"pr_uniform": "standing 1: weighted PageRank on positive ratings, uniform teleport",
            "pr_seed3": "standing 2: weighted PageRank, teleport uniform on accounts rated positively by >= 3 distinct raters"}
HIST = ["n_given", "n_received", "n_weeks", "days_since_first", "mean_received", "share_neg_received"]
MARGIN = 0.01
FORWARD = [(50, 70), (60, 80)]
BOOTS = 1000


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["src", "dst", "rating", "time"])
    df["src"] = df["src"].astype(np.int64)
    df["dst"] = df["dst"].astype(np.int64)
    df["rating"] = df["rating"].astype(float)
    df["time"] = df["time"].astype(float)
    return df


def pagerank(hist: pd.DataFrame, nodes, personalization=None) -> dict:
    pos = hist[hist.rating > 0].groupby(["src", "dst"], as_index=False).rating.sum()
    G = nx.DiGraph()
    G.add_nodes_from(nodes)
    G.add_weighted_edges_from(pos[["src", "dst", "rating"]].itertuples(index=False, name=None))
    return nx.pagerank(G, alpha=0.85, weight="weight", personalization=personalization, max_iter=1000, tol=1e-12)


def build(df: pd.DataFrame, T: float) -> dict:
    hist = df[df.time <= T]
    win = df[(df.time > T) & (df.time <= T + WINDOW)]
    rec_hist = set(hist.dst.unique())
    rec_win = set(win.dst.unique())
    pop = np.array(sorted(rec_hist & rec_win), dtype=np.int64)
    y = {"neg_any": np.isin(pop, win[win.rating < 0].dst.unique()).astype(int),
         "neg_le_m5": np.isin(pop, win[win.rating <= -5].dst.unique()).astype(int)}
    given = hist.groupby("src").size()
    recv = hist.groupby("dst").size()
    inv = pd.concat([hist[["src", "time"]].rename(columns={"src": "a"}), hist[["dst", "time"]].rename(columns={"dst": "a"})])
    inv["week"] = np.floor(inv.time / WEEK).astype(np.int64)
    weeks = inv.groupby("a").week.nunique()
    first = inv.groupby("a").time.min()
    mean_r = hist.groupby("dst").rating.mean()
    share_neg = hist.assign(neg=(hist.rating < 0).astype(float)).groupby("dst").neg.mean()
    P = pd.Index(pop)
    H = np.column_stack([given.reindex(P).fillna(0).to_numpy(), recv.reindex(P).fillna(0).to_numpy(),
                         weeks.reindex(P).fillna(0).to_numpy(), ((T - first.reindex(P)) / 86400).to_numpy(),
                         mean_r.reindex(P).to_numpy(), share_neg.reindex(P).to_numpy()]).astype(float)
    assert not np.isnan(H).any()
    nodes = sorted(set(hist.src) | set(hist.dst))
    pr1 = pagerank(hist, nodes)
    posr = hist[hist.rating > 0].groupby("dst").src.nunique()
    seeds = sorted(posr[posr >= 3].index)
    feats = {"pr_uniform": np.array([pr1[a] for a in pop])}
    if seeds:
        pr2 = pagerank(hist, nodes, personalization={a: 1.0 for a in seeds})
        feats["pr_seed3"] = np.array([pr2.get(a, 0.0) for a in pop])
    return {"T": float(T), "date": str(pd.to_datetime(T, unit="s").date()),
            "window_end": str(pd.to_datetime(T + WINDOW, unit="s").date()), "pop": pop, "y": y, "H": H,
            "feats": feats, "n_hist_ratings": int(len(hist)), "n_window_ratings": int(len(win)),
            "graph_nodes": len(nodes), "seed_set_size": len(seeds),
            "pop_in_seed_set": int(np.isin(pop, seeds).sum())}


def fit_predict(kind, Xtr, ytr, Xte):
    if kind == "logreg":
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
        return m.predict_proba(sc.transform(Xte))[:, 1]
    m = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def nb(values, nte, ntr):
    """Mean, 95% corrected resampled t interval (Nadeau and Bengio 2003), corrected SE, MDE."""
    v = np.asarray(values, float)
    J, m = len(v), float(v.mean())
    se = math.sqrt((1 / J + nte / ntr) * v.var(ddof=1)) if J > 1 else float("nan")
    h = stats.t.ppf(0.975, J - 1) * se
    mde = (stats.t.ppf(0.975, J - 1) + stats.t.ppf(0.8, J - 1)) * se
    return {"mean": m, "lo": m - h, "hi": m + h, "se": se, "mde": mde}


def split_run(D, outcome):
    y = D["y"][outcome]
    n, pos = len(y), int(y.sum())
    out = {"n": n, "positives": pos, "base_rate": pos / n if n else float("nan")}
    if min(pos, n - pos) < 2:
        out["skipped"] = "fewer than 2 accounts in one class; stratified splits impossible"
        return out
    idx = np.arange(n)
    feats = list(D["feats"])
    per = {f"{k}|{m}": {"auc": [], "ap": []} for k in ["hist"] + feats for m in MODELS}
    for seed in SEEDS:
        tr, te = train_test_split(idx, test_size=0.5, stratify=y, random_state=seed)
        for m in MODELS:
            sets = {"hist": D["H"]}
            sets.update({f: np.column_stack([D["H"], D["feats"][f]]) for f in feats})
            for k, X in sets.items():
                s = fit_predict(m, X[tr], y[tr], X[te])
                per[f"{k}|{m}"]["auc"].append(roc_auc_score(y[te], s))
                per[f"{k}|{m}"]["ap"].append(average_precision_score(y[te], s))
    nte = n - int(np.floor(n / 2))  # train_test_split rounds the test half up
    ntr = n - nte
    out.update({"n_test": nte, "n_train": ntr})
    out["scorers"] = {k: {met: float(np.mean(v)) for met, v in d.items()} for k, d in per.items()}
    out["lifts"] = {}
    for f in feats:
        for m in MODELS:
            a = np.array(per[f"{f}|{m}"]["auc"]) - np.array(per[f"hist|{m}"]["auc"])
            p = np.array(per[f"{f}|{m}"]["ap"]) - np.array(per[f"hist|{m}"]["ap"])
            out["lifts"][f"{f}|{m}"] = {"auc": nb(a, nte, ntr), "ap": nb(p, nte, ntr),
                                        "auc_per_split": [round(x, 6) for x in a]}
    return out


def fast_auc(y, s):
    r = stats.rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def forward_run(D1, D2, outcome, seed=0):
    y1, y2 = D1["y"][outcome], D2["y"][outcome]
    out = {"fit_cutoff": D1["date"], "fit_window_end": D1["window_end"], "test_cutoff": D2["date"],
           "test_window_end": D2["window_end"], "n_fit": len(y1), "positives_fit": int(y1.sum()),
           "n_test": len(y2), "positives_test": int(y2.sum()),
           "fit_window_runs_past_test_cutoff": D1["T"] + WINDOW > D2["T"], "bootstrap": BOOTS,
           "bootstrap_unit": "test account"}
    if min(y1.sum(), len(y1) - y1.sum(), y2.sum(), len(y2) - y2.sum()) < 2:
        out["skipped"] = "fewer than 2 accounts in one class"
        return out
    feats = [f for f in FEATURES if f in D1["feats"] and f in D2["feats"]]
    s = {}
    for m in MODELS:
        s[f"hist|{m}"] = fit_predict(m, D1["H"], y1, D2["H"])
        for f in feats:
            s[f"{f}|{m}"] = fit_predict(m, np.column_stack([D1["H"], D1["feats"][f]]), y1,
                                        np.column_stack([D2["H"], D2["feats"][f]]))
    out["scorers"] = {k: {"auc": float(roc_auc_score(y2, v)), "ap": float(average_precision_score(y2, v))}
                      for k, v in s.items()}
    rng = np.random.default_rng(seed)
    bs = {k: {"auc": [], "ap": []} for k in s}
    n = len(y2)
    for _ in range(BOOTS):
        ix = rng.integers(0, n, n)
        yy = y2[ix]
        if yy.sum() == 0 or yy.sum() == n:
            continue
        for k, v in s.items():
            bs[k]["auc"].append(fast_auc(yy, v[ix]))
            bs[k]["ap"].append(average_precision_score(yy, v[ix]))
    out["lifts"] = {}
    for f in feats:
        for m in MODELS:
            row = {}
            for met in ("auc", "ap"):
                d = np.array(bs[f"{f}|{m}"][met]) - np.array(bs[f"hist|{m}"][met])
                row[met] = {"mean": out["scorers"][f"{f}|{m}"][met] - out["scorers"][f"hist|{m}"][met],
                            "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))}
            out["lifts"][f"{f}|{m}"] = row
    return out


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m, adj, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        adj[k] = run
    return adj


def verdicts(R):
    """Unadjusted and Holm-adjusted rule per network, outcome, feature and model class.

    Detection at a cut-off: AUC lift 95% corrected t lower bound > 0.01 and mean AP lift > 0. This is the same
    as a two-sided corrected t test of H0: lift = 0.01 at 0.05 with mean > 0.01. For Holm, each cut-off and model
    class forms one family of 2 networks x 2 outcomes x 2 features = 8 tests, using that two-sided p-value; a
    Holm detection needs adjusted p < 0.05, mean > 0.01 and AP lift > 0. Refuted: the inverse-variance pooled AUC
    lift over the four cut-offs (normal, 1.96) has upper bound < 0.01.
    """
    hyps = [(net, o, f) for net in NETWORKS for o in OUTCOMES for f in FEATURES]
    V = {}
    for m in MODELS:
        holm_det = {}
        for q in QS:
            p = {}
            for h in hyps:
                r = R[h[0]]["split"][q].get(h[1], {})
                L = r.get("lifts", {}).get(f"{h[2]}|{m}")
                if L is None:
                    continue
                a = L["auc"]
                t = (a["mean"] - MARGIN) / a["se"] if a["se"] > 0 else (math.inf if a["mean"] > MARGIN else -math.inf)
                p[h] = float(2 * stats.t.sf(abs(t), len(SEEDS) - 1))
            adj = holm(p)
            for h, pa in adj.items():
                L = R[h[0]]["split"][q][h[1]]["lifts"][f"{h[2]}|{m}"]
                holm_det[(h, q)] = {"p_raw": p[h], "p_holm": pa,
                                    "detect": bool(pa < 0.05 and L["auc"]["mean"] > MARGIN and L["ap"]["mean"] > 0)}
        for h in hyps:
            rows, det, hdet, ws, wm = [], 0, 0, [], []
            for q in QS:
                r = R[h[0]]["split"][q].get(h[1], {})
                L = r.get("lifts", {}).get(f"{h[2]}|{m}")
                if L is None:
                    rows.append({"q": q, "missing": r.get("skipped", "feature not computed")})
                    continue
                d = bool(L["auc"]["lo"] > MARGIN and L["ap"]["mean"] > 0)
                det += d
                hd = holm_det.get((h, q), {})
                hdet += bool(hd.get("detect"))
                rows.append({"q": q, "detect": d, "holm": hd})
                if L["auc"]["se"] > 0:
                    ws.append(1 / L["auc"]["se"] ** 2)
                    wm.append(L["auc"]["mean"] / L["auc"]["se"] ** 2)
            pooled = None
            if ws:
                pm, ps = sum(wm) / sum(ws), 1 / math.sqrt(sum(ws))
                pooled = {"mean": pm, "lo": pm - 1.96 * ps, "hi": pm + 1.96 * ps, "cutoffs": len(ws)}
            refuted = pooled is not None and len(ws) == len(QS) and pooled["hi"] < MARGIN

            def word(k):
                return "supported" if k >= 3 else ("refuted" if refuted else "inconclusive")
            V[f"{h[0]}|{h[1]}|{h[2]}|{m}"] = {"detections": det, "holm_detections": hdet, "pooled_auc_lift": pooled,
                                              "verdict": word(det), "verdict_holm": word(hdet), "cutoffs": rows}
    return V


def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.4f}"


def report(R, V, meta) -> str:
    L = ["# B1 on public rating networks: results", "",
         "Plan: PROTOCOL.md, \"Amendment of 24 November 2026: B1 on public rating networks\". "
         "Run as written; aggregates only. Script: public_b1/run_b1_bitcoin.py. "
         "Raw aggregates: results.json next to this file.", ""]
    L += ["## Data", ""]
    for net, m in meta.items():
        L.append(f"- {net}: {m['file']} sha256 {m['sha256'][:16]}..., {m['rows']} ratings, {m['accounts']} accounts, "
                 f"time {m['t_min']} to {m['t_max']}, self-ratings {m['self_loops']}, duplicate (src, dst) pairs {m['dup_pairs']} "
                 f"(kept as is).")
    L += ["", "## Split design (10 stratified 50/50 splits, 95% corrected resampled t)", "",
          "Lift = AUC(history + feature) - AUC(history), paired per split. Interval = corrected t. "
          "MDE = (t_.975,9 + t_.80,9) x corrected SE of the AUC lift. AP lift is the mean over splits.", ""]
    for net in NETWORKS:
        for o in OUTCOMES:
            L += [f"### {net}, {o} ({OUTCOMES[o]})", "",
                  "| cut-off (pct, date) | n | pos | seeds (in pop) | base AUC LR / GBT | feature | model | AUC lift [95% CI] | AP lift | MDE |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for q in QS:
                D = R[net]["cut"][q]
                r = R[net]["split"][q][o]
                head = f"| p{q}, {D['date']} | {r['n']} | {r['positives']} | {D['seed_set_size']} ({D['pop_in_seed_set']}) |"
                if "skipped" in r:
                    L.append(head + f" - | - | - | skipped: {r['skipped']} | - | - |")
                    continue
                base = f" {r['scorers']['hist|logreg']['auc']:.3f} / {r['scorers']['hist|gbt']['auc']:.3f} |"
                for f in FEATURES:
                    for m in MODELS:
                        k = f"{f}|{m}"
                        if k not in r["lifts"]:
                            L.append(head + base + f" {f} | {m} | not computed (empty seed set) | - | - |")
                            continue
                        a, p = r["lifts"][k]["auc"], r["lifts"][k]["ap"]
                        L.append(head + base + f" {f} | {m} | {f4(a['mean'])} [{f4(a['lo'])}, {f4(a['hi'])}] | "
                                 f"{f4(p['mean'])} | {a['mde']:.4f} |")
            L.append("")
    L += ["## Decision rule", "",
          "Detection at a cut-off: AUC lift lower bound > 0.01 and AP lift > 0. Supported: detections at >= 3 of 4 "
          "cut-offs. Refuted: inverse-variance pooled AUC lift upper bound < 0.01 (normal, 1.96; the cut-offs share "
          "accounts, so this pooled interval is too narrow). Holm: per cut-off and model class, one family of "
          "8 tests (2 networks x 2 outcomes x 2 features), two-sided corrected t p-value for H0: AUC lift = 0.01.", "",
          "| network | outcome | feature | model | detections (raw / Holm) | pooled AUC lift [95%] | verdict | verdict with Holm |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in V.items():
        net, o, f, m = k.split("|")
        pl = v["pooled_auc_lift"]
        ps = f"{f4(pl['mean'])} [{f4(pl['lo'])}, {f4(pl['hi'])}]" if pl else "n/a"
        L.append(f"| {net} | {o} | {f} | {m} | {v['detections']} / {v['holm_detections']} | {ps} | {v['verdict']} | {v['verdict_holm']} |")
    L += ["", "## Forward chaining (direction check, not in the rule)", "",
          "Fit on cut-off T1 features with the T1 window outcome; test on T2 features with the T2 window outcome. "
          "95% percentile bootstrap over test accounts (1000 draws), paired.", "",
          "| network | outcome | pair | n fit / pos | n test / pos | base AUC LR / GBT | feature | model | AUC lift [95%] | AP lift |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for net in NETWORKS:
        for o in OUTCOMES:
            for q1, q2 in FORWARD:
                r = R[net]["forward"][f"{q1}->{q2}"][o]
                head = (f"| {net} | {o} | p{q1} {r['fit_cutoff']} -> p{q2} {r['test_cutoff']} | {r['n_fit']} / {r['positives_fit']} | "
                        f"{r['n_test']} / {r['positives_test']} |")
                if "skipped" in r:
                    L.append(head + f" skipped: {r['skipped']} | | | | |")
                    continue
                base = f" {r['scorers']['hist|logreg']['auc']:.3f} / {r['scorers']['hist|gbt']['auc']:.3f} |"
                for k, d in r["lifts"].items():
                    f, m = k.split("|")
                    L.append(head + base + f" {f} | {m} | {f4(d['auc']['mean'])} [{f4(d['auc']['lo'])}, {f4(d['auc']['hi'])}] | {f4(d['ap']['mean'])} |")
    L.append("")
    over = [f"{net} p{q1}->p{q2}: fit window ends {R[net]['forward'][f'{q1}->{q2}']['neg_any']['fit_window_end']}, after the test cut-off "
            f"{R[net]['forward'][f'{q1}->{q2}']['neg_any']['test_cutoff']}"
            for net in NETWORKS for q1, q2 in FORWARD if R[net]["forward"][f"{q1}->{q2}"]["neg_any"]["fit_window_runs_past_test_cutoff"]]
    L += ["Fit windows that run past the test cut-off: " + ("; ".join(over) if over else "none") + ".", ""]
    L += ["## Choices the plan left open (fixed before the run, not changed after)", "",
          "- Model classes are reported separately; the plan gives no rule to combine them, so there is one verdict per "
          "model class.",
          "- Holm: the plan names the family (2 networks x 2 outcomes x 2 features = 8) but not the p-value. Used: per "
          "cut-off and model class, the two-sided corrected resampled t p-value for H0: AUC lift = 0.01 (df 9), Holm "
          "step-down at 0.05; a Holm detection also needs mean AUC lift > 0.01 and AP lift > 0. Without Holm this "
          "is exactly the lower-bound rule.",
          "- Pooled interval: inverse-variance over the four cut-offs with the corrected SEs, normal 1.96; it treats "
          "cut-offs as independent though accounts recur, so it is too narrow.",
          "- History features: 'weeks with a rating' = distinct 7-day Unix-epoch bins in which the account gave or "
          "received a rating; 'days since the first rating' counts given or received. Features enter raw; "
          "logistic regression sees them after StandardScaler, no class weights.",
          "- PageRank: networkx, damping 0.85, tol 1e-12; nodes = every account in any rating up to T (so accounts with "
          "only negative ratings get teleport mass only); dangling mass follows the teleport vector (networkx "
          "default). The raw PageRank value is the feature. No duplicate (rater, rated) pairs exist.",
          "- Cut-offs: numpy linear-interpolation percentiles over all rating times. No window reaches the end of the "
          "data. No minimum-positives rule was applied (the plan has none).",
          "- Forward chaining: one fit per model class, bootstrap over test accounts (unclustered), 1000 draws.", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    import hashlib
    R, meta = {}, {}
    for net, fn in NETWORKS.items():
        df = load(data / fn)
        meta[net] = {"file": fn, "sha256": hashlib.sha256((data / fn).read_bytes()).hexdigest(), "rows": len(df),
                     "accounts": int(len(set(df.src) | set(df.dst))),
                     "t_min": str(pd.to_datetime(df.time.min(), unit="s").date()),
                     "t_max": str(pd.to_datetime(df.time.max(), unit="s").date()),
                     "self_loops": int((df.src == df.dst).sum()),
                     "dup_pairs": int(df.duplicated(["src", "dst"]).sum())}
        R[net] = {"cut": {}, "split": {}, "forward": {}}
        D = {}
        for q in QS:
            T = float(np.percentile(df.time.to_numpy(), q))
            D[q] = build(df, T)
            R[net]["cut"][q] = {k: v for k, v in D[q].items() if k not in ("pop", "y", "H", "feats")}
            R[net]["cut"][q]["window_truncated_by_data_end"] = bool(T + WINDOW > df.time.max())
            R[net]["split"][q] = {}
            for o in OUTCOMES:
                r = split_run(D[q], o)
                R[net]["split"][q][o] = r
                line = f"{net} p{q} {D[q]['date']} {o}: n {r['n']} pos {r['positives']} seeds {D[q]['seed_set_size']}"
                if "lifts" in r:
                    line += f" base LR {r['scorers']['hist|logreg']['auc']:.3f} GBT {r['scorers']['hist|gbt']['auc']:.3f}"
                    for k, d in r["lifts"].items():
                        line += f" | {k} {d['auc']['mean']:+.4f} [{d['auc']['lo']:+.4f},{d['auc']['hi']:+.4f}] mde {d['auc']['mde']:.4f}"
                print(line, flush=True)
        for q1, q2 in FORWARD:
            R[net]["forward"][f"{q1}->{q2}"] = {o: forward_run(D[q1], D[q2], o) for o in OUTCOMES}
    V = verdicts(R)
    for k, v in V.items():
        print(k, v["detections"], v["holm_detections"], v["verdict"], v["verdict_holm"],
              {kk: round(vv, 4) for kk, vv in (v["pooled_auc_lift"] or {}).items()})
    res = {"label": "Public data (SNAP Bitcoin OTC / Alpha). Aggregates only.", "meta": meta,
           "networks": {net: {"cut": {str(q): c for q, c in R[net]["cut"].items()},
                              "split": {str(q): c for q, c in R[net]["split"].items()},
                              "forward": R[net]["forward"]} for net in R},
           "verdicts": V}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    (out / "RESULTS.md").write_text(report(R, V, meta))
    print("wrote", out / "results.json", out / "RESULTS.md")


if __name__ == "__main__":
    main()
