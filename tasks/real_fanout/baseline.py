"""Real-data task on REP Web: who invites someone after week T.

REAL-DERIVED, PSEUDONYMIZED. Reads the REP Web files through rep_graphs.load_rep_web (path=,
REP_WEB_DIR or graphs/rep_web/); the files are not in this repo. Writes only aggregate metrics.

Snapshot. Invite edges with invite_week <= T. A user is present at T if their own invite edge is
dated <= T or if they have no inviter (roots). Target: the user is the parent of at least one
invite edge dated after T (to the end of the export, 2026-W44).

Population. Every feature must be known at T. The attested profile and the engagement features
come from awards with a known award week, and the source export dates awards only for its
Telegram-linked users. So the evaluation population is the present users with dated awards
(--att <att_asof_T.parquet>, column dated == "yes"); the graph features still use the whole forest.
Without --att the task runs on everyone with the export-time snapshot of the attested profile,
which is taken after T and leaks; that run is written to results_snapshot_att.json.

Feature sets (all as of T).
  activity    log1p(invites so far), log1p(invites in the two weeks before T), has inviter
  engagement  dated awards up to T in every family except referral-type awards (bucket), distinct
              award weeks (bucket), weeks since the last award (bucket)
  att         attested profile: att_social, att_onchain, att_trading (as of T)
The attested profile is tested as a nested comparison in one model class: activity, then
activity + engagement, then activity + engagement + att, each with logistic regression and with
gradient-boosted trees.

Graph scorers. invites so far; preferential attachment (total degree + 1); recency diffusion (the
recent-inviter indicator diffused on the forest, no labels); label propagation from the training
half's labels (random-walk normalization, after Zhou et al., 2003, alpha = 0.8; labels of users
outside the evaluation population are not used); personalized PageRank on the forest at T with
teleport proportional to attested mass (the paper's base operator on this graph); DeepWalk/NetMF
embedding (uniform walks, PPMI + truncated SVD, Qiu et al., 2018) plus activity; SIGN-style
two-hop mean features of activity and engagement plus an MLP (a precomputed GraphSAGE-mean, no
torch). Every scorer except the attested-teleport PPR and the "+att" models is free of the
attested profile; "best without att" is the best of those, picked per split on test AUC (which
favours the baseline).

Protocol. For each cut-off T, 10 stratified 50/50 splits of the evaluation population; learned
scorers fit on one half and every scorer is scored on the other. Intervals are 95% corrected
resampled t intervals over the splits (Nadeau and Bengio, 2003), which account for the overlap
between splits; a plain t interval over splits would be several times too narrow.
Metrics: AUC, average precision, precision@100 (ties broken at random, 20 draws), and AUC on the
users with no invites before T.

Second dated outcome (--outcome). Default "invites" is the target above. "new_award": the user earns
at least one award dated after T (to the end of the export), excluding referral-type awards;
"new_onchain_trading_award": the same restricted to the onchain, perps and prediction families.
Labels come from labels_asof_<T>.parquet (built from the source export's award weeks,
in --labels, default the --att directory); they exist only for the
dated population, so --att is required and --all-users is refused. Every feature stays strictly
as of T. This outcome is related to engagement by construction (users who earned awards recently
tend to keep earning them), and engagement predicts it; the nested test asks whether, given
activity and past award counts, weeks and recency, the families and levels a user holds (the
attested profile) add predictive lift.
"""
from __future__ import annotations

import argparse
import json
import math
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ATT = ["att_social", "att_onchain", "att_trading"]
ENG = ["eng_awards", "eng_weeks", "eng_recency"]
GRAPH = ["out_degree", "pref_attachment", "recency_diffusion", "label_propagation", "ppr_attested_teleport",
         "deepwalk_netmf", "sign_mlp"]
NESTED = ["activity", "activity+engagement", "activity+engagement+att"]
MODELS = ["logreg", "gbt"]
TOP_K = 100
ALPHA = 0.8


def week_minus(week: str, k: int) -> str:
    y, w = week.split("-W")
    d = pd.Timestamp.fromisocalendar(int(y), int(w), 1) - pd.Timedelta(weeks=k)
    iy, iw, _ = d.isocalendar()
    return f"{iy}-W{iw:02d}"


def snapshot(nodes: pd.DataFrame, edges: pd.DataFrame, T: str):
    pre, post = edges[edges.invite_week <= T], edges[edges.invite_week > T]
    present = nodes[~nodes.user_pid.isin(edges.child_pid) | nodes.user_pid.isin(pre.child_pid)]
    present = present.reset_index(drop=True)
    idx = pd.Series(np.arange(len(present)), index=present.user_pid)
    y = present.user_pid.isin(post.parent_pid).to_numpy().astype(int)
    src, dst = idx[pre.parent_pid].to_numpy(), idx[pre.child_pid].to_numpy()
    n = len(present)
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float).tocsr()
    out_deg = np.bincount(src, minlength=n).astype(float)
    recent = pre[pre.invite_week > week_minus(T, 2)]
    out_recent = np.bincount(idx[recent.parent_pid].to_numpy(), minlength=n).astype(float)
    has_parent = present.user_pid.isin(pre.child_pid).to_numpy().astype(float)
    return present, y, A, out_deg, out_recent, has_parent


def row_norm(A):
    d = np.asarray(A.sum(1)).ravel()
    return sp.diags(np.where(d > 0, 1 / np.maximum(d, 1), 0)) @ A


def diffuse(A, y0, alpha=ALPHA, steps=20):
    """f = alpha P f + (1 - alpha) y0, iterated: label propagation when y0 holds training labels."""
    P, f = row_norm(A), y0.astype(float).copy()
    for _ in range(steps):
        f = alpha * (P @ f) + (1 - alpha) * y0
    return f


def ppr(A, teleport, alpha=ALPHA, steps=50):
    """Personalized PageRank r = (1 - alpha) q + alpha P^T r on the undirected forest (paper's convention)."""
    q = teleport / teleport.sum()
    PT, r = row_norm(A).T.tocsr(), q.copy()
    dangling = np.asarray(A.sum(1)).ravel() == 0
    for _ in range(steps):
        r = (1 - alpha) * q + alpha * (PT @ r + r * dangling)  # dangling nodes keep their mass (self-loop)
    return r


def deepwalk_netmf(A, seed, walks=10, length=20, window=5, dim=32):
    """Uniform random walks (node2vec with p = q = 1, i.e. DeepWalk), then PPMI + truncated SVD."""
    rng = np.random.default_rng(seed)
    n, indptr, ind = A.shape[0], A.indptr, A.indices
    deg = np.diff(indptr)
    starts = np.repeat(np.flatnonzero(deg > 0), walks)
    W = np.empty((len(starts), length), dtype=np.int64)
    W[:, 0] = starts
    for t in range(1, length):
        cur = W[:, t - 1]
        W[:, t] = ind[indptr[cur] + (rng.random(len(cur)) * deg[cur]).astype(np.int64)]
    rows, cols = [], []
    for off in range(1, window + 1):
        rows += [W[:, :-off].ravel(), W[:, off:].ravel()]
        cols += [W[:, off:].ravel(), W[:, :-off].ravel()]
    C = sp.coo_matrix((np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()
    total, r, c = C.sum(), np.asarray(C.sum(1)).ravel(), np.asarray(C.sum(0)).ravel()
    C = C.tocoo()
    pmi = np.log(C.data * total / (r[C.row] * c[C.col]))
    keep = pmi > 0
    M = sp.coo_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=(n, n)).tocsr()
    return TruncatedSVD(dim, random_state=seed).fit_transform(M)


def p_at_k(y, s, rng, k=TOP_K, draws=20):
    """Precision@k with ties broken at random, averaged over draws."""
    return float(np.mean([y[np.lexsort((rng.random(len(s)), -s))[:k]].mean() for _ in range(draws)]))


def nb_interval(values, n_test, n_train, bounds=None) -> dict:
    """Mean and 95% corrected resampled t interval (Nadeau and Bengio, 2003), clipped to bounds."""
    v = np.asarray(values, float)
    J, m = len(v), float(v.mean())
    if J < 2 or v.std(ddof=1) == 0:
        return {"mean": round(m, 4), "lo": round(m, 4), "hi": round(m, 4), "n": J}
    h = stats.t.ppf(0.975, J - 1) * math.sqrt((1 / J + n_test / n_train) * v.var(ddof=1))
    lo, hi = m - h, m + h
    if bounds:
        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
    return {"mean": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": J}


def fit_predict(kind, Xtr, ytr, Xte, seed):
    if kind == "logreg":
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        return m.predict_proba(sc.transform(Xte))[:, 1]
    if kind == "gbt":
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                           class_weight="balanced", random_state=seed).fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    sc = StandardScaler().fit(Xtr)
    m = MLPClassifier((64,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=seed)
    return m.fit(sc.transform(Xtr), ytr).predict_proba(sc.transform(Xte))[:, 1]


LABEL_COL = {"new_award": "y_new_award", "new_onchain_trading_award": "y_new_onchain_trading_award"}
OUT_NAME = {"invites": None, "new_award": "results_new_award.json",
            "new_onchain_trading_award": "results_new_award_onchain_trading.json"}


def run(nodes, edges, T, seeds, att=None, all_users=False, att_snapshot=False, labels=None, outcome="invites"):
    present, y, A, out_deg, out_recent, has_parent = snapshot(nodes, edges, T)
    if att is not None:
        extra = att.drop(columns=ATT) if att_snapshot else att  # keep the node file's snapshot profile
        present = present.drop(columns=[] if att_snapshot else ATT).merge(extra, on="user_pid", how="left")
        evalpop = np.ones(len(present), bool) if all_users else (present["dated"] == "yes").to_numpy()
    else:
        evalpop = np.ones(len(present), bool)
    if outcome != "invites":
        lab = present[["user_pid"]].merge(labels[["user_pid", LABEL_COL[outcome]]], on="user_pid", how="left")
        lab = lab[LABEL_COL[outcome]].to_numpy()
        assert not np.isnan(lab[evalpop].astype(float)).any(), "label missing for a dated user"
        y = np.nan_to_num(lab.astype(float)).astype(int)  # users outside the population: 0, never scored
    Xact = np.column_stack([np.log1p(out_deg), np.log1p(out_recent), has_parent])
    Xatt = pd.get_dummies(present[ATT].fillna("missing").astype(str)).to_numpy(float)
    Xeng = (pd.get_dummies(present[ENG].fillna("missing").astype(str)).to_numpy(float)
            if att is not None else np.zeros((len(present), 0)))
    feats = {"activity": Xact, "activity+engagement": np.hstack([Xact, Xeng]),
             "activity+engagement+att": np.hstack([Xact, Xeng, Xatt])}
    lvl = {"0": 0.0, "1": 1.0, "2+": 2.0, "1+": 1.0}
    mass = sum(present[c].map(lvl).fillna(0).to_numpy() for c in ATT)
    X0, P = feats["activity+engagement"], row_norm(A)  # SIGN features carry no attested profile
    Xsign = np.hstack([X0, P @ X0, P @ (P @ X0)])
    graph_static = {"out_degree": out_deg, "pref_attachment": np.asarray(A.sum(1)).ravel() + 1,
                    "recency_diffusion": diffuse(A, (out_recent > 0).astype(float)),
                    "ppr_attested_teleport": ppr(A, mass + 1e-3)}
    pop = np.flatnonzero(evalpop)
    keys = GRAPH + [f"{f}|{m}" for f in NESTED for m in MODELS]
    per = {k: {"auc": [], "ap": [], "p@100": [], "auc_no_prior_invites": []} for k in keys}
    lift_eng, lift_best = {m: {"auc": [], "ap": []} for m in MODELS}, {m: {"auc": [], "ap": []} for m in MODELS}
    rng = np.random.default_rng(0)
    for seed in seeds:
        tr, te = train_test_split(pop, test_size=0.5, stratify=y[pop], random_state=seed)
        s = {k: v[te] for k, v in graph_static.items()}
        y0 = np.zeros(len(y))
        y0[tr] = y[tr]
        s["label_propagation"] = diffuse(A, y0)[te]
        emb = np.hstack([deepwalk_netmf(A, seed), Xact])
        s["deepwalk_netmf"] = fit_predict("logreg", emb[tr], y[tr], emb[te], seed)
        s["sign_mlp"] = fit_predict("mlp", Xsign[tr], y[tr], Xsign[te], seed)
        for f in NESTED:
            for m in MODELS:
                s[f"{f}|{m}"] = fit_predict(m, feats[f][tr], y[tr], feats[f][te], seed)
        z = out_deg[te] == 0
        for k, v in s.items():
            per[k]["auc"].append(roc_auc_score(y[te], v))
            per[k]["ap"].append(average_precision_score(y[te], v))
            per[k]["p@100"].append(p_at_k(y[te], v, rng))
            per[k]["auc_no_prior_invites"].append(roc_auc_score(y[te][z], v[z]))
        for m in MODELS:
            full, eng = per[f"activity+engagement+att|{m}"], per[f"activity+engagement|{m}"]
            no_att = [g for g in GRAPH if g != "ppr_attested_teleport"] + \
                [f"{f}|{mm}" for f in NESTED[:2] for mm in MODELS]
            best = max(no_att, key=lambda k: per[k]["auc"][-1])
            for met in ("auc", "ap"):
                lift_eng[m][met].append(full[met][-1] - eng[met][-1])
                lift_best[m][met].append(full[met][-1] - per[best][met][-1])
    lift_raw = {"att_over_engagement": {m: [round(x, 6) for x in lift_eng[m]["auc"]] for m in MODELS},
                "att_over_best_without_att": {m: [round(x, 6) for x in lift_best[m]["auc"]] for m in MODELS}}
    nte = len(pop) - len(pop) // 2  # train_test_split puts the ceiling in the test half
    ntr = len(pop) - nte
    out = {k: {met: nb_interval(v, nte, ntr, (0.0, 1.0)) for met, v in d.items()} for k, d in per.items()}
    setup = {"T": T, "outcome": outcome, "outcome_window": f"after {T} to 2026-W44", "seeds": len(seeds),
             "population": ("all present at T" if att is None or all_users
                            else "present at T, awards dated (Telegram-linked)"),
             "evaluated_users": int(len(pop)), "positives": int(y[pop].sum()),
             "positives_no_prior_invites": int(y[pop][out_deg[pop] == 0].sum()),
             "base_rate": round(float(y[pop].mean()), 5), "graph_users_at_T": int(len(y)),
             "edges_at_T": int(A.nnz // 2), "n_test": int(nte), "n_train": int(ntr)}
    return {"setup": setup, "scorers": out,
            "lift_att_over_engagement": {m: {k: nb_interval(v, nte, ntr) for k, v in d.items()}
                                         for m, d in lift_eng.items()},
            "lift_att_over_best_without_att": {m: {k: nb_interval(v, nte, ntr) for k, v in d.items()}
                                               for m, d in lift_best.items()},
            "lift_auc_per_split": lift_raw}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None, help="REP Web directory (else REP_WEB_DIR or graphs/rep_web/)")
    ap.add_argument("--T", nargs="+", default=["2026-W38", "2026-W39", "2026-W40"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--att", default=None,
                    help="directory with att_asof_<T>.parquet per cut-off (built from the source export's "
                         "award weeks; not in the data copy, see README)")
    ap.add_argument("--att-snapshot", action="store_true",
                    help="with --att: take the population and engagement from the as-of-T files but the "
                         "attested profile from the node file's export-time snapshot (isolates the time leak)")
    ap.add_argument("--all-users", action="store_true",
                    help="with --att: evaluate on every present user; the engagement columns then carry "
                         "an 'undated' level, i.e. the Telegram-linked indicator")
    ap.add_argument("--outcome", default="invites", choices=["invites", *LABEL_COL],
                    help="invites (default, the original task), new_award, new_onchain_trading_award")
    ap.add_argument("--labels", default=None,
                    help="directory with labels_asof_<T>.parquet for the award outcomes (default: --att)")
    ap.add_argument("--out", default=None, help="default: results.json with --att, results_snapshot_att.json "
                    "without; results_new_award.json / results_new_award_onchain_trading.json for the award outcomes")
    a = ap.parse_args(argv)
    if a.outcome != "invites" and (not a.att or a.all_users):
        ap.error("the award outcomes are dated only for the dated population: need --att, no --all-users")
    return a


def command(a):
    """Record the effective options with placeholders for local paths."""
    argv = ["python", "tasks/real_fanout/baseline.py"]
    if a.path:
        argv.extend(["--path", "/path/to/rep_web"])
    argv.extend(["--T", *a.T, "--seeds", str(a.seeds)])
    if a.att:
        argv.extend(["--att", "/path/to/att_asof_dir"])
    if a.att_snapshot:
        argv.append("--att-snapshot")
    if a.all_users:
        argv.append("--all-users")
    argv.extend(["--outcome", a.outcome])
    if a.labels:
        argv.extend(["--labels", "/path/to/labels_dir"])
    if a.out:
        public = ("results_dated_snapshot_att.json", "results_confound_check.json")
        argv.extend(["--out", a.out if a.out in public else "/path/to/output.json"])
    return shlex.join(argv)


def main():
    from rep_graphs import rep_web_tables

    a = parse_args()
    nodes, edges = rep_web_tables(a.path)
    res = {"label": "REAL-DERIVED (REP Web, pseudonymized). Aggregate metrics only. Exploratory, not preregistered.",
           "dataset": "REP Web export 2026-10-30, all invite edges",
           "outcome": {"invites": "invites someone after T",
                       "new_award": "earns a new award after T (referral-type awards excluded)",
                       "new_onchain_trading_award": "earns a new onchain, perps or prediction award after T"}[a.outcome],
           "attested_profile": ("export snapshot 2026-10-30 (after T)" if (not a.att or a.att_snapshot)
                                else "as of T, from dated awards"),
           "engagement": "as of T, from dated awards; 'undated' level for the rest" if a.att else "not used",
           "command": command(a),
           "cutoffs": {}}
    for T in a.T:
        att = pd.read_parquet(Path(a.att) / f"att_asof_{T}.parquet") if a.att else None
        labels = (pd.read_parquet(Path(a.labels or a.att) / f"labels_asof_{T}.parquet")
                  if a.outcome != "invites" else None)
        r = run(nodes, edges, T, list(range(a.seeds)), att, a.all_users, a.att_snapshot, labels, a.outcome)
        res["cutoffs"][T] = r
        st = r["setup"]
        print(f"\n{T}: {st['evaluated_users']:,} users, {st['positives']} positives "
              f"({st['positives_no_prior_invites']} first-time), base rate {st['base_rate']:.4f}")
        for k, d in r["scorers"].items():
            print(f"  {k:38s} AUC {d['auc']['mean']:.3f} [{d['auc']['lo']:.3f}, {d['auc']['hi']:.3f}]  "
                  f"AP {d['ap']['mean']:.3f} [{d['ap']['lo']:.3f}, {d['ap']['hi']:.3f}]  P@100 {d['p@100']['mean']:.3f}  "
                  f"AUC(no prior) {d['auc_no_prior_invites']['mean']:.3f}")
        for m in MODELS:
            le, lb = r["lift_att_over_engagement"][m], r["lift_att_over_best_without_att"][m]
            print(f"  lift of att over activity+engagement ({m}): AUC {le['auc']['mean']:+.3f} "
                  f"[{le['auc']['lo']:+.3f}, {le['auc']['hi']:+.3f}]  AP {le['ap']['mean']:+.3f} "
                  f"[{le['ap']['lo']:+.3f}, {le['ap']['hi']:+.3f}];  over best without att: AUC {lb['auc']['mean']:+.3f} "
                  f"[{lb['auc']['lo']:+.3f}, {lb['auc']['hi']:+.3f}]")
    out = a.out or OUT_NAME[a.outcome] or ("results.json" if a.att else "results_snapshot_att.json")
    (HERE / out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
