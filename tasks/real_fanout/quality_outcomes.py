"""Quality outcomes on REP Web: do the attested profile and standing predict them beyond activity
and engagement? REAL-DERIVED, PSEUDONYMIZED. Writes aggregate metrics only.

Outcomes (labels from quality_labels_asof_<T>_to_<END>.parquet, built from the source export's
award weeks; features strictly up to T):
  invites          invites someone in the window (reference row, from the invite edges)
  retention        at least one new award in the window (y_new_award of baseline.py)
  repeat           new awards in at least 2 distinct weeks of the window
  new_fee          a new fee-family fact in the window
  fee_levelup      among holders of a fee fact at T: a higher level of a fee fact held at T
  new_connection   a new connected wallet or X account in the window
  *_x              the same counting only fact types already dated at or before T (no rollouts)
  fee_levelup_nowallet  level-ups outside weeks in which the user connected a wallet
Population: present at T, awards dated, at least one dated award at or before T ("seen");
"@paperpop" keeps baseline.py's population (present at T, awards dated).

Feature sets: activity; + engagement; + attested profile; + standing (on top of engagement, and on
top of the profile). Standing = log of personalized PageRank (alpha 0.85) on the forest at T whose
teleport is the conserved-transport mass (w = 0.5 down the invite edges) of the seed mass as of T.

Designs:
  split    10 stratified 50/50 splits per cut-off, window to 2026-W44, corrected resampled t
           intervals (Nadeau and Bengio), MDE as in mde.py.               (--design split)
  nobatch  the same with the 13 batch inviters' subtrees removed.         (--design nobatch)
  forward  fit at T1 on (T1, T1+h], evaluate at T2 = T1+h on (T2, T2+h]; bootstrap over test
           users clustered by inviter.                                    (--design forward)
  --assemble merges the three raw files into results_quality_<outcome>.json and a summary.

  python tasks/real_fanout/quality_outcomes.py --aux <aux_dir> --raw <dir> --design split
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from baseline import ATT, ENG, deepwalk_netmf, diffuse, fit_predict, nb_interval, ppr, row_norm, week_minus
from rep_graphs import rep_web_tables

HERE = Path(__file__).resolve().parent
END = "2026-W44"
CUTS = ["2026-W38", "2026-W39", "2026-W40"]
PAIRS = [("2026-W38", "2026-W40", "2026-W42"), ("2026-W40", "2026-W42", "2026-W44"),
         ("2026-W38", "2026-W41", "2026-W44")]  # (T1, T2 = T1 + h, end of the test window)
OUTCOMES = ["invites", "retention", "retention_x", "repeat", "repeat_x", "new_fee", "new_fee_x",
            "fee_levelup", "fee_levelup_nowallet", "new_connection"]
PAPERPOP = ["invites", "retention"]
SETS = {"activity": "A", "activity+engagement": "AE", "activity+engagement+att": "AEP",
        "activity+engagement+standing": "AES", "activity+engagement+att+standing": "AEPS"}
MODELS = ["logreg", "gbt"]
GRAPH_NO_ATT = ["out_degree", "pref_attachment", "recency_diffusion", "label_propagation", "deepwalk_netmf",
                "sign_mlp"]
GRAPH_ATT = ["ppr_attested_teleport", "standing"]
LIFTS = {"att_over_engagement": ("AEP", "AE"), "standing_over_engagement": ("AES", "AE"),
         "standing_over_att": ("AEPS", "AEP"), "att_and_standing_over_engagement": ("AEPS", "AE")}
ALPHA_STANDING, W_TRANSPORT, EPS = 0.85, 0.5, 1e-3
CATS = {"att_social": ["0", "1", "2+", "suppressed"], "att_onchain": ["0", "1", "2+", "suppressed"],
        "att_trading": ["0", "1+", "suppressed"], "eng_awards": ["0", "1_5", "6_20", "gt_20", "suppressed"],
        "eng_weeks": ["0", "1", "2_3", "4+", "suppressed"], "eng_recency": ["none", "0_1", "2_4", "5+", "suppressed"]}
MIN_POS = 30
K = 5


def dummies(df, cols):
    return np.column_stack([(df[c].to_numpy() == v).astype(float) for c in cols for v in CATS[c]])


def batch_subtrees(nodes, edges):
    """The batch inviters (criterion of the paper's Q1, re-derived) and every node below them."""
    idx = pd.Series(np.arange(len(nodes)), index=nodes.user_pid)
    child, parent = idx[edges.child_pid].to_numpy(), idx[edges.parent_pid].to_numpy()

    def sig(col, neg):
        v = nodes[col].to_numpy()
        x = (v != neg).astype(float)
        x[v == "suppressed"] = np.nan
        return x
    N, pc, sc = len(nodes), sig("fees", "none")[child], sig("att_social", "0")[child]
    m = np.bincount(parent, minlength=N)
    cnt = lambda x: (np.bincount(parent, weights=np.nan_to_num(x), minlength=N),
                     np.bincount(parent, weights=(~np.isnan(x)).astype(float), minlength=N))
    (kp, npd), (ks, nsd) = cnt(pc), cnt(sc)
    cand = np.flatnonzero(m >= 10)
    a = 0.01 / len(cand)
    fl = (stats.binom.cdf(kp[cand], npd[cand], np.nanmean(pc)) < a) & (stats.binom.cdf(ks[cand], nsd[cand], np.nanmean(sc)) < a)
    inv = cand[fl]
    kids = pd.Series(child).groupby(parent).apply(list).to_dict()
    sub, stack = np.zeros(N, bool), list(inv)
    while stack:
        v = stack.pop()
        sub[v] = True
        stack.extend(kids.get(v, []))
    return len(inv), int(m[inv].sum()), set(nodes.user_pid[sub])


def standing_feature(A, parent, out_deg, seed):
    """log PPR (alpha .85) with teleport = conserved transport (w = .5 down the forest) of the seed mass."""
    st = seed.astype(float).copy()
    has = parent >= 0
    for _ in range(64):  # the forest is shallow; this iterates the top-down recursion to its fixed point
        new = seed.astype(float).copy()
        new[has] += W_TRANSPORT * st[parent[has]] / out_deg[parent[has]]
        if np.allclose(new, st, rtol=0, atol=1e-12):
            break
        st = new
    return np.log(ppr(A, st, alpha=ALPHA_STANDING)), st


def build(nodes, edges, aux, T, end, drop=None):
    """Everything known at T (features, graph scorers) and the labels of the window (T, end]."""
    if drop:
        nodes = nodes[~nodes.user_pid.isin(drop)]
        edges = edges[~edges.child_pid.isin(drop) & ~edges.parent_pid.isin(drop)]
    pre = edges[edges.invite_week <= T]
    post = edges[(edges.invite_week > T) & (edges.invite_week <= end)]
    present = nodes[~nodes.user_pid.isin(edges.child_pid) | nodes.user_pid.isin(pre.child_pid)].reset_index(drop=True)
    n = len(present)
    idx = pd.Series(np.arange(n), index=present.user_pid)
    src, dst = idx[pre.parent_pid].to_numpy(), idx[pre.child_pid].to_numpy()
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float).tocsr()
    out_deg = np.bincount(src, minlength=n).astype(float)
    recent = pre[pre.invite_week > week_minus(T, 2)]
    out_recent = np.bincount(idx[recent.parent_pid].to_numpy(), minlength=n).astype(float)
    parent = -np.ones(n, int)
    parent[dst] = src
    att = pd.read_parquet(Path(aux) / f"att_asof_{T}.parquet")
    lab = pd.read_parquet(Path(aux) / f"quality_labels_asof_{T}_to_{end}.parquet")
    P = present[["user_pid"]].merge(att, on="user_pid", how="left").merge(lab, on="user_pid", how="left")
    assert (P.user_pid.to_numpy() == present.user_pid.to_numpy()).all()
    dated = (P.dated == "yes").to_numpy()
    seen = dated & (P.seen_by_T == 1).to_numpy()
    y = {"invites": present.user_pid.isin(post.parent_pid).to_numpy().astype(int)}
    for o in OUTCOMES[1:]:
        y[o] = np.nan_to_num(P["y_" + o].to_numpy(float)).astype(int)
    y["stars"] = np.nan_to_num(P["y_stars"].to_numpy(float)).astype(int)
    holder = seen & (P.fee_holder == 1).to_numpy()
    Xact = np.column_stack([np.log1p(out_deg), np.log1p(out_recent), (parent >= 0).astype(float)])
    Xeng, Xatt = dummies(P, ENG), dummies(P, ATT)
    lvl = {"0": 0.0, "1": 1.0, "2+": 2.0, "1+": 1.0}
    seed = (P.evm_fee_lvl.map({"0": 0.0, "1_3": 1.0, "4+": 2.0}).fillna(0).to_numpy()
            + 0.5 * P.att_onchain.map(lvl).fillna(0).to_numpy() + 0.1 * P.att_social.map(lvl).fillna(0).to_numpy())
    seed = np.where(dated, seed, 0.0) + EPS  # undated users: the profile cannot be placed before T
    stand, _ = standing_feature(A, parent, out_deg, seed)
    mass = sum(P[c].map(lvl).fillna(0).to_numpy() for c in ATT)  # the existing scorer's teleport
    S = stand[:, None]
    feats = {"A": Xact, "AE": np.hstack([Xact, Xeng]), "AEP": np.hstack([Xact, Xeng, Xatt]),
             "AES": np.hstack([Xact, Xeng, S]), "AEPS": np.hstack([Xact, Xeng, Xatt, S])}
    Pn = row_norm(A)
    X0 = feats["AE"]
    static = {"out_degree": out_deg, "pref_attachment": np.asarray(A.sum(1)).ravel() + 1,
              "recency_diffusion": diffuse(A, (out_recent > 0).astype(float)),
              "ppr_attested_teleport": ppr(A, mass + EPS), "standing": stand}
    return {"T": T, "end": end, "pid": present.user_pid.to_numpy(), "A": A, "y": y, "feats": feats,
            "Xsign": np.hstack([X0, Pn @ X0, Pn @ (Pn @ X0)]), "static": static, "out_deg": out_deg,
            "pops": {"seen": seen, "paperpop": dated, "holder": holder}, "n_graph": n, "edges": int(A.nnz // 2)}


def pop_of(outcome):
    return "holder" if outcome.startswith("fee_levelup") else "seen"


def mde(values, nte, ntr):
    v = np.asarray(values, float)
    J = len(v)
    se = math.sqrt((1 / J + nte / ntr) * v.var(ddof=1))
    return round((stats.t.ppf(0.975, J - 1) + stats.t.ppf(0.8, J - 1)) * se, 4)


def split_run(D, outcome, popkey, seeds, emb, graph=True):
    y, pop = D["y"][outcome], np.flatnonzero(D["pops"][popkey])
    setup = {"T": D["T"], "window": f"after {D['T']} to {D['end']}", "population": popkey,
             "evaluated_users": int(len(pop)), "positives": int(y[pop].sum()),
             "base_rate": round(float(y[pop].mean()), 5), "graph_users_at_T": D["n_graph"], "splits": len(seeds)}
    if min(y[pop].sum(), len(pop) - y[pop].sum()) < MIN_POS:
        return {"setup": setup, "skipped": f"fewer than {MIN_POS} users in one class"}
    keys = [f"{s}|{m}" for s in SETS.values() for m in MODELS] + GRAPH_ATT + (GRAPH_NO_ATT if graph else [])
    per = {k: {"auc": [], "ap": []} for k in keys}
    lifts = {f"{name}|{m}": {"auc": [], "ap": []} for name in LIFTS for m in MODELS}
    best = {f"{name}|{m}": {"auc": [], "ap": []} for name in ("att_over_best_without_att", "standing_over_best_without_att")
            for m in MODELS}
    best_name = []
    for seed in seeds:
        tr, te = train_test_split(pop, test_size=0.5, stratify=y[pop], random_state=seed)
        s = {k: D["static"][k][te] for k in GRAPH_ATT}
        if graph:
            s.update({k: D["static"][k][te] for k in ("out_degree", "pref_attachment", "recency_diffusion")})
            y0 = np.zeros(len(y))
            y0[tr] = y[tr]
            s["label_propagation"] = diffuse(D["A"], y0)[te]
            e = np.hstack([emb[seed], D["feats"]["A"]])
            s["deepwalk_netmf"] = fit_predict("logreg", e[tr], y[tr], e[te], seed)
            s["sign_mlp"] = fit_predict("mlp", D["Xsign"][tr], y[tr], D["Xsign"][te], seed)
        for f in SETS.values():
            for m in MODELS:
                s[f"{f}|{m}"] = fit_predict(m, D["feats"][f][tr], y[tr], D["feats"][f][te], seed)
        for k, v in s.items():
            per[k]["auc"].append(roc_auc_score(y[te], v))
            per[k]["ap"].append(average_precision_score(y[te], v))
        for name, (a, b) in LIFTS.items():
            for m in MODELS:
                for met in ("auc", "ap"):
                    lifts[f"{name}|{m}"][met].append(per[f"{a}|{m}"][met][-1] - per[f"{b}|{m}"][met][-1])
        if graph:
            no_att = GRAPH_NO_ATT + [f"{f}|{m}" for f in ("A", "AE") for m in MODELS]
            b = max(no_att, key=lambda k: per[k]["auc"][-1])
            best_name.append(b)
            for m in MODELS:
                for met in ("auc", "ap"):
                    best[f"att_over_best_without_att|{m}"][met].append(per[f"AEP|{m}"][met][-1] - per[b][met][-1])
                    best[f"standing_over_best_without_att|{m}"][met].append(per[f"AES|{m}"][met][-1] - per[b][met][-1])
    nte = len(pop) - len(pop) // 2
    ntr = len(pop) - nte
    setup.update({"n_test": int(nte), "n_train": int(ntr)})
    iv = lambda d, b=None: {met: nb_interval(v, nte, ntr, b) for met, v in d.items()}
    out = {"setup": setup, "scorers": {k: iv(d, (0.0, 1.0)) for k, d in per.items()},
           "lifts": {k: {**iv(d), "mde_auc": mde(d["auc"], nte, ntr), "mde_ap": mde(d["ap"], nte, ntr),
                         "auc_per_split": [round(x, 6) for x in d["auc"]]} for k, d in lifts.items()}}
    if graph:
        out["lifts_over_best_without_att"] = {k: {**iv(d), "mde_auc": mde(d["auc"], nte, ntr)} for k, d in best.items()}
        out["best_without_att_picked"] = pd.Series(best_name).value_counts().to_dict()
        g = {k: out["scorers"][k]["auc"]["mean"] for k in GRAPH_NO_ATT}
        out["best_graph_baseline_without_att"] = {"name": max(g, key=g.get), "auc": max(g.values())}
    return out


def fast_auc(y, s):
    r = stats.rankdata(s)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def forward_run(D1, D2, outcome, clusters, boots, seed=0):
    popkey = pop_of(outcome)
    y1, y2 = D1["y"][outcome], D2["y"][outcome]
    tr, te = np.flatnonzero(D1["pops"][popkey]), np.flatnonzero(D2["pops"][popkey])
    setup = {"fit_cutoff": D1["T"], "fit_window": f"after {D1['T']} to {D1['end']}", "test_cutoff": D2["T"],
             "test_window": f"after {D2['T']} to {D2['end']}", "population": popkey,
             "n_fit": int(len(tr)), "positives_fit": int(y1[tr].sum()), "n_test": int(len(te)),
             "positives_test": int(y2[te].sum()), "bootstrap": boots, "bootstrap_unit": "inviter (roots are singletons)"}
    if min(y1[tr].sum(), y2[te].sum(), len(tr) - y1[tr].sum(), len(te) - y2[te].sum()) < MIN_POS:
        return {"setup": setup, "skipped": f"fewer than {MIN_POS} users in one class of one window"}
    s = {k: D2["static"][k][te] for k in GRAPH_ATT + ["out_degree", "pref_attachment", "recency_diffusion"]}
    # label propagation on the T2 graph from the labels of the fit window, which are known at T2
    y0 = pd.Series(y1[tr], index=D1["pid"][tr]).reindex(D2["pid"]).fillna(0).to_numpy()
    s["label_propagation"] = diffuse(D2["A"], y0)[te]
    s["sign_mlp"] = fit_predict("mlp", D1["Xsign"][tr], y1[tr], D2["Xsign"][te], seed)
    for f in SETS.values():
        for m in MODELS:
            s[f"{f}|{m}"] = fit_predict(m, D1["feats"][f][tr], y1[tr], D2["feats"][f][te], seed)
    yt = y2[te]
    point = {k: {"auc": round(float(roc_auc_score(yt, v)), 4), "ap": round(float(average_precision_score(yt, v)), 4)}
             for k, v in s.items()}
    no_att = ["out_degree", "pref_attachment", "recency_diffusion", "label_propagation", "sign_mlp"] + \
        [f"{f}|{m}" for f in ("A", "AE") for m in MODELS]
    b = max(no_att, key=lambda k: point[k]["auc"])  # picked on the test window, which favours the baseline
    pairs = {f"{name}|{m}": (f"{a}|{m}", f"{c}|{m}") for name, (a, c) in LIFTS.items() for m in MODELS}
    pairs.update({f"att_over_best_without_att|{m}": (f"AEP|{m}", b) for m in MODELS})
    pairs.update({f"standing_over_best_without_att|{m}": (f"AES|{m}", b) for m in MODELS})
    cl = pd.Series(clusters.reindex(D2["pid"][te]).to_numpy())
    cl = cl.where(cl.notna(), pd.Series(D2["pid"][te])).to_numpy()
    groups = list(pd.Series(np.arange(len(te))).groupby(cl).apply(lambda g: g.to_numpy()))
    rng = np.random.default_rng(seed)
    need = sorted({k for p in pairs.values() for k in p})
    ba, bp = {k: [] for k in need}, {k: [] for k in need}
    for _ in range(boots):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        yy = yt[ix]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        for k in need:
            ba[k].append(fast_auc(yy, s[k][ix]))
            bp[k].append(average_precision_score(yy, s[k][ix]) if k.split("|")[0] in ("AE", "AEP", "AES") else np.nan)
    ba, bp = {k: np.array(v) for k, v in ba.items()}, {k: np.array(v) for k, v in bp.items()}

    def ci(obs, d):
        if np.isnan(d).any():
            return None
        return {"mean": round(float(obs), 4), "lo": round(float(np.percentile(d, 2.5)), 4),
                "hi": round(float(np.percentile(d, 97.5)), 4), "se": round(float(d.std(ddof=1)), 5),
                "mde": round(float(2.8 * d.std(ddof=1)), 4)}
    lifts = {k: {"auc": ci(point[a]["auc"] - point[c]["auc"], ba[a] - ba[c]),
                 "ap": ci(point[a]["ap"] - point[c]["ap"], bp[a] - bp[c])} for k, (a, c) in pairs.items()}
    setup["test_clusters"] = len(groups)
    return {"setup": setup, "scorers": point, "lifts": lifts, "best_without_att": b}


def cell(v):
    return int(v) if v >= K or v == 0 else "<5"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=None, help="REP Web directory (else REP_WEB_DIR or graphs/rep_web/)")
    ap.add_argument("--aux", help="directory with att_asof_<T>.parquet and quality_labels_asof_<T>_to_<END>.parquet")
    ap.add_argument("--raw", required=True, help="directory for the raw per-design JSON files")
    ap.add_argument("--design", choices=["split", "nobatch", "forward"])
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--boots", type=int, default=1000)
    a = ap.parse_args()
    raw = Path(a.raw)
    if a.assemble:
        return assemble(raw)
    nodes, edges = rep_web_tables(a.path)
    seeds = list(range(a.seeds))
    res = {"label": "REAL-DERIVED (REP Web, pseudonymized). Aggregate metrics only. Exploratory; protocol fixed "
                    "before modelling.", "design": a.design, "runs": {}}
    if a.design in ("split", "nobatch"):
        drop = None
        if a.design == "nobatch":
            k, inv, drop = batch_subtrees(nodes, edges)
            res["batch"] = {"inviters": k, "their_invitees": inv, "nodes_removed": len(drop)}
            print("batch:", res["batch"])
        res["stars_counts"] = {}
        for T in CUTS:
            D = build(nodes, edges, a.aux, T, END, drop)
            res["stars_counts"][T] = {"positives_seen_by_T": cell(D["y"]["stars"][D["pops"]["seen"]].sum()),
                                      "users_seen_by_T": int(D["pops"]["seen"].sum())}
            emb = {s: deepwalk_netmf(D["A"], s) for s in seeds} if a.design == "split" else None
            todo = [(o, pop_of(o)) for o in OUTCOMES] + [(o, "paperpop") for o in PAPERPOP if a.design == "split"]
            for o, pk in todo:
                key = o + ("@paperpop" if pk == "paperpop" else "")
                r = split_run(D, o, pk, seeds, emb, graph=a.design == "split")
                res["runs"].setdefault(key, {})[T] = r
                st = r["setup"]
                line = f"{T} {key:28s} n {st['evaluated_users']:5d} pos {st['positives']:5d}"
                if "skipped" not in r:
                    L = r["lifts"]
                    line += "  " + "  ".join(
                        f"{nm} {r['scorers'][nm + '|logreg']['auc']['mean']:.3f}" for nm in ("A", "AE", "AEP", "AES"))
                    for nm in ("att_over_engagement", "standing_over_engagement"):
                        for m in MODELS:
                            d = L[f"{nm}|{m}"]
                            line += f" | {nm[:8]} {m} {d['auc']['mean']:+.3f} [{d['auc']['lo']:+.3f},{d['auc']['hi']:+.3f}] mde {d['mde_auc']:.3f}"
                print(line, flush=True)
            (raw / f"raw_{a.design}.json").write_text(json.dumps(res, indent=1) + "\n")
    else:
        clusters = edges.set_index("child_pid").parent_pid
        for T1, T2, E2 in PAIRS:
            D1, D2 = build(nodes, edges, a.aux, T1, T2), build(nodes, edges, a.aux, T2, E2)
            for o in OUTCOMES:
                r = forward_run(D1, D2, o, clusters, a.boots)
                res["runs"].setdefault(o, {})[f"{T1}->{T2}"] = r
                st = r["setup"]
                line = f"{T1}->{T2} {o:22s} fit {st['n_fit']}/{st['positives_fit']} test {st['n_test']}/{st['positives_test']}"
                if "skipped" not in r:
                    line += "  " + "  ".join(f"{nm} {r['scorers'][nm + '|logreg']['auc']:.3f}" for nm in ("A", "AE", "AEP", "AES"))
                    for nm in ("att_over_engagement", "standing_over_engagement"):
                        for m in MODELS:
                            d = r["lifts"][f"{nm}|{m}"]["auc"]
                            line += f" | {nm[:8]} {m} {d['mean']:+.3f} [{d['lo']:+.3f},{d['hi']:+.3f}]"
                print(line, flush=True)
            (raw / "raw_forward.json").write_text(json.dumps(res, indent=1) + "\n")


def assemble(raw):
    R = {d: json.loads((raw / f"raw_{d}.json").read_text()) for d in ("split", "nobatch", "forward")
         if (raw / f"raw_{d}.json").exists()}
    summary = {"label": R["split"]["label"], "stars_counts": R["split"].get("stars_counts"),
               "batch": R.get("nobatch", {}).get("batch"), "outcomes": {}}
    for key in R["split"]["runs"]:
        out = {"label": R["split"]["label"], "outcome": key,
               "split_design": R["split"]["runs"][key],
               "split_design_without_batch_subtrees": R.get("nobatch", {}).get("runs", {}).get(key),
               "forward_chaining": R.get("forward", {}).get("runs", {}).get(key)}
        (HERE / f"results_quality_{key.replace('@', '_')}.json").write_text(json.dumps(out, indent=1) + "\n")
        s = {}
        for dname, block in (("split", out["split_design"]), ("nobatch", out["split_design_without_batch_subtrees"]),
                             ("forward", out["forward_chaining"])):
            if not block:
                continue
            s[dname] = {}
            for T, r in block.items():
                row = {"setup": r["setup"]}
                if "skipped" in r:
                    row["skipped"] = r["skipped"]
                else:
                    row["auc"] = {k: (v["auc"]["mean"] if isinstance(v["auc"], dict) else v["auc"]) for k, v in r["scorers"].items()}
                    row["ap"] = {k: (v["ap"]["mean"] if isinstance(v["ap"], dict) else v["ap"]) for k, v in r["scorers"].items()}
                    row["lifts"] = {k: {m: v[m] for m in ("auc", "ap", "mde_auc") if m in v} for k, v in r["lifts"].items()}
                    for extra in ("lifts_over_best_without_att", "best_graph_baseline_without_att", "best_without_att",
                                  "best_without_att_picked"):
                        if extra in r:
                            row[extra] = r[extra]
                s[dname][T] = row
        summary["outcomes"][key] = s
    (raw / "results_quality_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("wrote", len(summary["outcomes"]), "outcome files and the summary")


if __name__ == "__main__":
    main()
