"""STAGED, NOT RUN. SybilRank (Cao et al. 2012) on the real REP Web invite forest: where do the 13
batch inviters' subtrees rank?

Method (Cao et al. 2012, NSDI, Sec. 4):
  - undirected, unweighted graph: the invite forest (child -- parent), 35,991 nodes, 30,808 edges;
  - total trust (= number of nodes, arbitrary scale) split evenly over the trusted seeds;
  - early-terminated power iteration of the random walk, T_i(v) = sum_{u ~ v} T_{i-1}(u) / deg(u),
    for w = ceil(log2 n) steps (O(log n));
  - rank by degree-normalized trust T_w(v) / deg(v); low = sybil-like.
  Nodes of degree 0 (single-node trees) cannot be ranked and are excluded from evaluation; seeds are
  excluded from evaluation (their trust is set by construction).

Batch label (positive class), re-derived from the criterion of the paper:
  inviters with >= 10 invitees whose paying-invitee count and X/FC-attested-invitee count are both
  below the forest-wide invitee rates at binomial lower-tail level 0.01 / (number of such inviters).
  a3 finds 13 inviters, 9,712 invitees. The script records the count it finds and warns if it is not
  13. Primary positives: the batch inviters' direct invitees. Secondary: the full subtrees (the 13
  inviters plus all their descendants).

Seed choice (stated; CLI --seed-rule):
  paid100_onchain2 (main)  fees == gte_100 and att_onchain == 2+ (on-chain history is the attestation
                           an attacker cannot buy within the horizon, MODEL.md sec. 2)
  paid100                  fees == gte_100
  random                   as many seeds as the main rule, uniform over eligible nodes, 20 draws
  In every rule, nodes inside a batch full subtree are not eligible as seeds (count recorded), so the
  label cannot leak through the seed set.

Outputs aggregates only (no ids, no per-node values): AUC (Mann-Whitney, ties = 1/2) of separating
batch nodes from the rest by SybilRank score, percentile distribution of batch nodes, zero-trust
shares, per-subtree median percentile (subtrees ordered by size), a degree-only baseline AUC, and a
walk-length sensitivity (w/2, w, w+1, 2w; the forest is bipartite, so parity matters).
Writes out/sybilrank_batches.json.

Run:
    python -I sybilrank_batches.py            # all seed rules
    python -I sybilrank_batches.py --dry-run  # plan, parquet schema, toy check
"""
import argparse, json, os, sys, time

import numpy as np
import scipy.sparse as sp
from scipy import stats
from scipy.stats import rankdata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "core")))
import datapaths
_D = datapaths.forest_prefix()   # stops with a message on first use if --data-dir was not given
OUT = os.path.join(HERE, "out")
OUT_FILE = os.path.join(OUT, "sybilrank_batches.json")
SEED_RULES = ["paid100_onchain2", "paid100", "random"]
N_RANDOM_DRAWS = 20
MIN_INVITEES = 10          # a3_farm.py
FAMILY_ALPHA = 0.01        # a3_farm.py, Bonferroni over inviters with >= MIN_INVITEES
EXPECTED_BATCH = 13
Q = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


# ---------------- core ----------------
def sybilrank(A, seeds, w):
    """A: symmetric csr adjacency. Returns degree-normalized trust after w steps (0 where deg = 0)."""
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    inv = np.where(deg > 0, 1 / np.maximum(deg, 1), 0.0)
    T = np.zeros(n); T[seeds] = n / len(seeds)
    for _ in range(w):
        T = A @ (T * inv)
    return T * inv, deg


def auc_low_is_positive(score, pos):
    """P(score_neg > score_pos) + 1/2 P(tie): AUC of flagging positives as low-trust."""
    r = rankdata(score)                       # ascending, midranks for ties
    n_pos = int(pos.sum()); n_neg = len(score) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    u_neg = r[~pos].sum() - n_neg * (n_neg + 1) / 2
    return float(u_neg / (n_pos * n_neg))


def pct_of(score):
    return rankdata(score) / len(score)      # midrank percentile in (0, 1]; low = little trust


def evaluate(score, deg, seed_mask, pos_inv, pos_sub, subtree_id, n_sub):
    ev = (deg > 0) & ~seed_mask
    s = score[ev]; pinv = pos_inv[ev]; psub = pos_sub[ev]; sid = subtree_id[ev]
    p = pct_of(s)
    keep = ~(psub & ~pinv)
    out = dict(n_eval=int(ev.sum()), n_pos_invitees=int(pinv.sum()), n_pos_subtrees=int(psub.sum()),
               # invitee AUC: negatives exclude the other nodes of batch subtrees (inviters, descendants)
               auc_invitees=auc_low_is_positive(s[keep], pinv[keep]), auc_subtrees=auc_low_is_positive(s, psub),
               auc_degree_only_invitees=auc_low_is_positive(deg[ev][keep].astype(float), pinv[keep]),
               pct_quantiles_invitees=dict(zip([str(x) for x in Q], np.quantile(p[pinv], Q).round(4).tolist())),
               pct_quantiles_rest=dict(zip([str(x) for x in Q], np.quantile(p[~psub], Q).round(4).tolist())),
               share_invitees_bottom10=float((p[pinv] <= 0.10).mean()),
               share_invitees_bottom_batchshare=float((p[pinv] <= pinv.mean()).mean()),
               share_zero_trust_invitees=float((s[pinv] == 0).mean()),
               share_zero_trust_rest=float((s[~psub] == 0).mean()))
    per = []
    for j in range(n_sub):
        mj = (sid == j) & pinv
        if mj.any():
            per.append(dict(subtree_rank_by_size=j, n_invitees=int(mj.sum()),
                            median_pct=float(np.median(p[mj])), share_zero_trust=float((s[mj] == 0).mean())))
    out["per_subtree_invitees"] = per
    return out


# ---------------- data ----------------
def load_graph():
    import pandas as pd
    n = pd.read_parquet((_D + "nodes_user.parquet")); e = pd.read_parquet((_D + "edges_invited_by.parquet"))
    idx = pd.Series(np.arange(len(n)), index=n.user_pid.values)
    child = idx.loc[e.child_pid.values].values; parent = idx.loc[e.parent_pid.values].values
    N = len(n)
    A = sp.csr_matrix((np.ones(2 * len(child)), (np.r_[child, parent], np.r_[parent, child])), shape=(N, N))
    A.sum_duplicates(); A.data[:] = 1.0
    return n.reset_index(drop=True), child, parent, A


def batch_inviters(n, child, parent):
    """a3_farm.py criterion, re-derived on integer indices."""
    def sig(col, neg):
        v = n[col].values; x = (v != neg).astype(float); x[v == "suppressed"] = np.nan; return x
    paid = sig("fees", "none"); soc = sig("att_social", "0")
    pc, sc = paid[child], soc[child]
    p0p, p0s = np.nanmean(pc), np.nanmean(sc)
    N = len(n)
    m = np.bincount(parent, minlength=N)
    kp = np.bincount(parent, weights=np.nan_to_num(pc), minlength=N)
    np_ = np.bincount(parent, weights=~np.isnan(pc), minlength=N)
    ks = np.bincount(parent, weights=np.nan_to_num(sc), minlength=N)
    ns = np.bincount(parent, weights=~np.isnan(sc), minlength=N)
    cand = np.nonzero(m >= MIN_INVITEES)[0]
    alpha = FAMILY_ALPHA / len(cand)
    fl = (stats.binom.cdf(kp[cand], np_[cand], p0p) < alpha) & (stats.binom.cdf(ks[cand], ns[cand], p0s) < alpha)
    return cand[fl], dict(n_candidates=int(len(cand)), invitee_rate_paid=float(p0p), invitee_rate_social=float(p0s))


def labels(N, child, parent, inviters):
    kids = [[] for _ in range(N)]
    for c, p in zip(child, parent):
        kids[p].append(c)
    pos_inv = np.zeros(N, bool); pos_inv[child[np.isin(parent, inviters)]] = True
    pos_sub = np.zeros(N, bool); subtree_id = -np.ones(N, int)
    # subtree id = the batch inviter whose direct invitee the node is, ordered by invitee count (desc)
    order = sorted(inviters, key=lambda i: -len(kids[i]))
    for j, i in enumerate(order):
        subtree_id[np.array(kids[i], int)] = j
        stack = [i]
        while stack:
            v = stack.pop(); pos_sub[v] = True; stack.extend(kids[v])
    return pos_inv, pos_sub, subtree_id, len(order)


def seed_masks(n, rule, eligible, k_main, rng):
    if rule == "paid100_onchain2":
        return [eligible & (n.fees.values == "gte_100") & (n.att_onchain.values == "2+")]
    if rule == "paid100":
        return [eligible & (n.fees.values == "gte_100")]
    if rule == "random":
        el = np.nonzero(eligible)[0]; out = []
        for _ in range(N_RANDOM_DRAWS):
            mk = np.zeros(len(eligible), bool); mk[rng.choice(el, size=k_main, replace=False)] = True; out.append(mk)
        return out
    raise ValueError(rule)


def run(rules):
    t0 = time.time()
    n, child, parent, A = load_graph()
    N = len(n)
    inviters, binfo = batch_inviters(n, child, parent)
    pos_inv, pos_sub, subtree_id, n_sub = labels(N, child, parent, inviters)
    w0 = int(np.ceil(np.log2(N)))
    walks = sorted({max(1, w0 // 2), w0, w0 + 1, 2 * w0})
    eligible = ~pos_sub
    k_main = int(seed_masks(n, "paid100_onchain2", eligible, 0, None)[0].sum())
    excl = {r: int(seed_masks(n, r, np.ones(N, bool), 0, None)[0][pos_sub].sum()) for r in ["paid100_onchain2", "paid100"]}
    res = dict(label="real data: REP Web invite forest (aggregates only)",
               method="SybilRank, Cao et al. 2012: seeds share total trust n, w-step power iteration, rank by T/deg",
               n_nodes=N, n_edges=int(len(child)), n_isolated=int((np.asarray(A.sum(1)).ravel() == 0).sum()),
               batch=dict(n_inviters=int(len(inviters)), expected=EXPECTED_BATCH,
                          warning=None if len(inviters) == EXPECTED_BATCH else "batch inviter count differs from a3_farm.py",
                          n_invitees=int(pos_inv.sum()), n_full_subtree_nodes=int(pos_sub.sum()), **binfo),
               walk_main=w0, walks=walks,
               seed_eligibility="nodes outside every batch full subtree",
               seeds_excluded_inside_batch=excl, rules={})
    rng = np.random.default_rng(12)
    for rule in rules:
        masks = seed_masks(n, rule, eligible, k_main, rng)
        rr = dict(n_seeds=int(masks[0].sum()), n_draws=len(masks), by_walk={})
        for w in walks:
            evs = []
            for mk in masks:
                score, deg = sybilrank(A, np.nonzero(mk)[0], w)
                evs.append(evaluate(score, deg, mk, pos_inv, pos_sub, subtree_id, n_sub))
            if len(evs) == 1:
                rr["by_walk"][str(w)] = evs[0]
            else:
                a_i = np.array([e["auc_invitees"] for e in evs]); a_s = np.array([e["auc_subtrees"] for e in evs])
                rr["by_walk"][str(w)] = dict(auc_invitees_mean=float(a_i.mean()),
                                             auc_invitees_ci95=np.percentile(a_i, [2.5, 97.5]).tolist(),
                                             auc_subtrees_mean=float(a_s.mean()),
                                             auc_subtrees_ci95=np.percentile(a_s, [2.5, 97.5]).tolist(),
                                             share_zero_trust_invitees_mean=float(np.mean([e["share_zero_trust_invitees"] for e in evs])),
                                             median_pct_invitees_mean=float(np.mean([e["pct_quantiles_invitees"]["0.5"] for e in evs])))
        res["rules"][rule] = rr
    res["runtime_s"] = round(time.time() - t0, 1)
    return res


# ---------------- dry run ----------------
def toy_check():
    """Toy graph, no real data: two honest stars joined to a seed, one 'batch' star hanging off a leaf."""
    edges = [(0, 1), (0, 2), (0, 3), (3, 4), (3, 5), (5, 6), (6, 7), (6, 8), (6, 9), (6, 10)]
    s_, d_ = np.array(edges).T
    A = sp.csr_matrix((np.ones(2 * len(s_)), (np.r_[s_, d_], np.r_[d_, s_])), shape=(12, 12))  # node 11 isolated
    score, deg = sybilrank(A, np.array([0]), int(np.ceil(np.log2(12))))
    assert score[11] == 0 and deg[11] == 0
    pos = np.zeros(12, bool); pos[[7, 8, 9, 10]] = True
    a = auc_low_is_positive(score[deg > 0], pos[deg > 0]); assert 0.0 <= a <= 1.0
    assert auc_low_is_positive(np.array([0., 0., 1., 1.]), np.array([True, True, False, False])) == 1.0
    assert auc_low_is_positive(np.array([1., 1., 1., 1.]), np.array([True, True, False, False])) == 0.5
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed-rule", default="all", choices=["all"] + SEED_RULES)
    a = ap.parse_args()
    rules = SEED_RULES if a.seed_rule == "all" else [a.seed_rule]
    print("sybilrank_batches.py plan (nothing is computed on data in --dry-run)")
    print(f"  data directory given: {bool(os.environ.get('REP_BENCH_DATA_DIR'))}")
    print(f"  seed rules: {rules}  random draws: {N_RANDOM_DRAWS}  walk: ceil(log2 n) plus w/2, w+1, 2w")
    print(f"  output: {OUT_FILE}")
    if a.dry_run:
        try:
            import pyarrow.parquet as pq          # metadata only, no rows read
            need = {"nodes": ((_D + "nodes_user.parquet"), {"user_pid", "fees", "att_social", "att_onchain"}),
                    "edges": ((_D + "edges_invited_by.parquet"), {"child_pid", "parent_pid"})}
            for k, (f, cols) in need.items():
                have = set(pq.read_schema(f).names)
                print(f"  schema {k}: required columns present: {cols <= have}")
        except Exception as ex:                    # noqa: BLE001
            print("  schema check skipped:", type(ex).__name__, ex)
        print("  toy check:", "ok" if toy_check() else "FAILED")
        return
    os.makedirs(OUT, exist_ok=True)
    res = run(rules)
    with open(OUT_FILE, "w") as f:
        json.dump(res, f, indent=1, default=float)
    print("wrote", OUT_FILE, "in", res["runtime_s"], "s")


if __name__ == "__main__":
    main()
