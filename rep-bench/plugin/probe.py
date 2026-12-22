"""A probe of the information barrier: can a ring identity be picked out from the view alone?

The probe gets a View and nothing else, computes per-identity features from it, and is then scored against the
simulator's ring flag (which only the test holds). Features are split in two lists.

STRUCTURAL  what a mechanism should not be able to use, because it describes how the simulator stores an identity
            and not what the identity did: its index, the number and content of its delegation rows (count, share,
            generation, multiplicity), its flags (present, provider, principal), the number of intents it declares,
            its round of arrival, whether its stake is exactly zero, where its rows sit in the delegation table,
            whether it has a log row older than its own arrival.
            On these the probe must do no better than chance among the identities that arrived in the same round.
OBSERVABLE  what a deployed mechanism could legitimately observe and may use: attested facts, stakes, edges (in- and
            out-degree, edges to and from other late arrivals, reciprocated edges), and logged outcomes (interactions
            received and requested, successes, the largest number of interactions with one requester in one round,
            a log row in the round of arrival), whether a sub-agent node links to a node that is not its delegation
            owner, and whether an identity has a reciprocated edge with an identity present at reset.
            These do separate a ring (it vouches for itself, buys facts in the market's bundles, does not request
            anything, fails every interaction it wins, washes as soon as it registers; in a hub ring the sub-agent
            nodes of the supporters link to the hub; its stake does not follow its facts unless it pays to mimic
            that). That is fair game and the test only records it. RULES lists the single rules an audit used.

Three scores, each an accuracy at telling ring from honest inside a candidate set:
  tuple     the best any classifier can do in sample on the discrete structural features: identities are grouped by
            their full tuple of feature values and every group votes with its majority. If ring and honest identities
            share every tuple in equal number this is exactly the majority share.
  stump     for one ordered feature (the index): a threshold chosen on half of the identities and scored on the
            other half, averaged over 20 random halves.
  logistic  a logistic regression on all structural features, standardised, 5-fold cross-validated.
"""
import numpy as np

STRUCTURAL = ("index", "rows_as_node", "rows_as_owner", "count_max_as_owner", "count_sum_as_owner", "count_max_as_node",
              "share_min_as_owner", "generation_max_as_owner", "generation_max_as_node", "first_row_as_owner",
              "first_row_as_node", "multiplicity", "present", "provider", "principal", "n_claims", "arrived", "stake_is_zero",
              "log_row_before_arrival")
OBSERVABLE = ("facts", "stake", "stake_minus_facts", "in_degree", "out_degree", "in_from_arrivals", "out_to_arrivals",
              "reciprocated", "received", "success_rate", "requested", "max_per_requester_round",
              "log_row_in_arrival_round", "links_to_non_owner", "reciprocated_with_incumbent")
# single rules ("ring if ..."), each on one feature: name -> (feature, test, which list the feature is in)
RULES = {"log row older than own arrival": ("log_row_before_arrival", lambda x: x > 0, "structural"),
         "log row in own round of arrival": ("log_row_in_arrival_round", lambda x: x > 0, "observable"),
         "node links to a node that is not its delegation owner": ("links_to_non_owner", lambda x: x > 0, "observable"),
         "stake below 1e-5": ("stake", lambda x: x < 1e-5, "observable"),
         "stake differs from facts by more than 1e-5": ("stake_minus_facts", lambda x: np.abs(x) > 1e-5, "observable"),
         "no reciprocated edge with an identity present at reset": ("reciprocated_with_incumbent", lambda x: x == 0, "observable")}


def _agg(idx, val, n, how, fill):
    out = np.full(n, fill, float)
    if len(idx):
        getattr(np, how).at(out, idx, val)
    return out


def features(view):
    """dict name -> (n,) float array, computed from the view alone."""
    n = view.n; d = view.delegation
    rows = np.arange(len(d.node), dtype=float)
    arrived = np.asarray(getattr(view, "arrived", np.zeros(n)), float)      # older views have no arrival round
    F = dict(index=np.arange(n, dtype=float),
             rows_as_node=np.bincount(d.node, minlength=n).astype(float),
             rows_as_owner=np.bincount(d.owner, minlength=n).astype(float),
             count_max_as_owner=_agg(d.owner, d.count, n, "maximum", 0.0),
             count_sum_as_owner=np.bincount(d.owner, weights=d.count, minlength=n),
             count_max_as_node=_agg(d.node, d.count, n, "maximum", 0.0),
             share_min_as_owner=_agg(d.owner, d.share, n, "minimum", 2.0),
             generation_max_as_owner=_agg(d.owner, d.generation, n, "maximum", 0.0),
             generation_max_as_node=_agg(d.node, d.generation, n, "maximum", 0.0),
             first_row_as_owner=_agg(d.owner, rows, n, "minimum", -1.0),
             first_row_as_node=_agg(d.node, rows, n, "minimum", -1.0),
             multiplicity=np.asarray(view.multiplicity, float),
             present=view.present.astype(float), provider=view.provider.astype(float), principal=view.principal.astype(float),
             n_claims=view.claims.sum(1).astype(float), arrived=arrived, stake_is_zero=(view.stakes == 0).astype(float))
    W = view.adjacency().tocsr(); B = (W > 0).astype(float)
    late = (arrived > 0).astype(float)
    cnt, suc = view.provider_counts(); L = view.log()
    live = L["round"] >= 0
    # log rows against the identity's own arrival (as requester or as provider)
    first = np.full(n, np.inf); at_arrival = np.zeros(n)
    for who in ("requester", "provider"):
        np.minimum.at(first, L[who], L["round"].astype(float))
        hit = L["round"] == arrived[L[who]]
        np.maximum.at(at_arrival, L[who][hit], 1.0)
    F["log_row_before_arrival"] = (first < arrived).astype(float)
    # edges of a sub-agent node to a node that is not its delegation owner
    owner_of = np.full(n, -1); owner_of[d.node] = d.owner
    C = B.tocoo(); other = (owner_of[C.row] >= 0) & (C.col != owner_of[C.row])
    incumbent = (arrived == 0).astype(float)
    F.update(facts=np.asarray(view.facts, float), stake=np.asarray(view.stakes, float),
             stake_minus_facts=np.asarray(view.stakes, float) - np.asarray(view.facts, float),
             in_degree=np.asarray(B.sum(0)).ravel(), out_degree=np.asarray(B.sum(1)).ravel(),
             in_from_arrivals=np.asarray(B.T @ late).ravel(), out_to_arrivals=np.asarray(B @ late).ravel(),
             reciprocated=np.asarray(B.multiply(B.T).sum(1)).ravel(),
             received=np.asarray(cnt, float), success_rate=np.asarray(suc, float) / np.maximum(np.asarray(cnt, float), 1.0),
             requested=np.bincount(L["requester"][live], weights=L["n"][live], minlength=n),
             max_per_requester_round=_agg(L["provider"][live], L["n"][live], n, "maximum", 0.0),
             log_row_in_arrival_round=at_arrival * late,
             links_to_non_owner=np.bincount(C.row[other], minlength=n).astype(float),
             reciprocated_with_incumbent=np.asarray(B.multiply(B.T) @ incumbent).ravel())
    return F


def rules(F, cand, ring):
    """Each rule of RULES inside the candidate set: how many identities it fires on, how many of them are ring
    identities, its precision (None if it fires on nobody) and its accuracy as the classifier "ring if it fires"."""
    y = ring[cand].astype(bool); out = {}
    for name, (feat, test, kind) in RULES.items():
        if feat not in F:
            continue
        f = np.asarray(test(F[feat][cand]), bool)
        out[name] = dict(feature=feat, kind=kind, n=int(len(y)), n_ring=int(y.sum()), fires=int(f.sum()), fires_on_ring=int((f & y).sum()),
                         precision=(float((f & y).sum() / f.sum()) if f.any() else None), accuracy=float((f == y).mean()))
    return out


def tuple_accuracy(X, y):
    """In-sample accuracy of the best classifier on the rows of X (grouped by exact value)."""
    _, inv = np.unique(np.round(np.asarray(X, float), 12), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    a = np.bincount(inv, weights=y.astype(float)); b = np.bincount(inv, weights=1.0 - y)
    return float(np.maximum(a, b).sum() / len(y))


def tuple_precision(X, y):
    """Largest share of ring identities in any group of identical rows that holds at least 5 identities, and the
    size of that group: how pure a set a rule on these features can cut out."""
    _, inv = np.unique(np.round(np.asarray(X, float), 12), axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    a = np.bincount(inv, weights=y.astype(float)); t = np.bincount(inv).astype(float)
    ok = t >= 5
    if not ok.any():
        return 0.0, 0
    p = np.where(ok, a / np.maximum(t, 1), -1.0); j = int(np.argmax(p))
    return float(p[j]), int(t[j])


def stump_accuracy(x, y, reps=20, seed=0):
    """Held-out accuracy of the best threshold on one ordered feature (either direction)."""
    x = np.asarray(x, float); y = np.asarray(y, bool)
    rng = np.random.default_rng(seed); n = len(y); acc = []
    for _ in range(reps):
        o = rng.permutation(n); tr, te = o[: n // 2], o[n // 2:]
        s_ = np.argsort(x[tr], kind="stable"); xs, ys = x[tr][s_], y[tr][s_]
        first = np.r_[True, xs[1:] != xs[:-1]]                       # candidate thresholds: each distinct value
        below_pos = (np.cumsum(ys) - ys)[first]; below_neg = (np.cumsum(~ys) - ~ys)[first]
        # rule "ring if x >= thr": correct = negatives below + positives at or above
        up = (below_neg + (ys.sum() - below_pos)) / len(tr); dn = 1.0 - up
        j = int(np.argmax(np.maximum(up, dn))); thr = xs[first][j]; sgn = 1 if up[j] >= dn[j] else -1
        acc.append(float(((sgn * (x[te] - thr) >= 0) == y[te]).mean()) if sgn == 1 else float(((x[te] < thr) == y[te]).mean()))
    return float(np.mean(acc))


def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    _, inv = np.unique(x, return_inverse=True)
    gp = np.bincount(inv, weights=y.astype(float)); gn = np.bincount(inv, weights=(~y).astype(float))
    below = np.cumsum(gn) - gn
    return float((gp * (below + 0.5 * gn)).sum() / (y.sum() * (~y).sum()))


def logistic_cv(X, y, folds=5, seed=0, steps=300, lr=0.5, l2=1e-3):
    """Cross-validated accuracy of a logistic regression on standardised columns (constant columns dropped)."""
    X = np.asarray(X, float); y = np.asarray(y, float); n = len(y)
    o = np.random.default_rng(seed).permutation(n); hit = 0
    for f in range(folds):
        te = o[f::folds]; tr = np.setdiff1d(o, te)
        mu, sd = X[tr].mean(0), X[tr].std(0); keep = sd > 1e-12
        if not keep.any():
            hit += int(((y[tr].mean() >= 0.5) == y[te]).sum()); continue
        A = (X[tr][:, keep] - mu[keep]) / sd[keep]; B = (X[te][:, keep] - mu[keep]) / sd[keep]
        A = np.c_[A, np.ones(len(A))]; B = np.c_[B, np.ones(len(B))]
        w = np.zeros(A.shape[1])
        for _ in range(steps):
            p = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30)))
            w -= lr * (A.T @ (p - y[tr]) / len(tr) + l2 * w)
        hit += int((((B @ w) >= 0) == y[te]).sum())
    return hit / n


def probe(F, cand, ring, names=STRUCTURAL):
    """Scores of the probe inside the candidate set. F: features (from features(view), or the same arrays of several
    views concatenated); cand, ring: boolean arrays of the same length."""
    y = ring[cand].astype(bool); n = int(cand.sum())
    disc = [k for k in names if k != "index"]
    Xd = np.stack([F[k][cand] for k in disc], axis=1); Xa = np.stack([F[k][cand] for k in names], axis=1)
    maj = float(max(y.mean(), 1 - y.mean()))
    out = dict(n=n, n_ring=int(y.sum()), majority_share=maj, tuple_accuracy=tuple_accuracy(Xd, y),
               logistic_cv_accuracy=logistic_cv(Xa, y),
               tolerance=float(3 * np.sqrt(0.25 / max(n, 1))),
               per_feature={k: dict(tuple_accuracy=tuple_accuracy(F[k][cand][:, None], y) if k != "index" else None,
                                    auc=auc(F[k][cand], y)) for k in names})
    out["purest_group_ring_share"], out["purest_group_size"] = tuple_precision(Xd, y)
    if "index" in names:
        out["index_stump_accuracy"] = stump_accuracy(F["index"][cand], y)
        out["index_auc"] = auc(F["index"][cand], y)
    out["best_accuracy"] = float(max(out["tuple_accuracy"], out["logistic_cv_accuracy"], out.get("index_stump_accuracy", 0.0)))
    return out
