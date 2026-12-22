"""Shared model pieces for the ABM (simulation seeded by real data).

Never prints or writes user ids. Ids are used only to build integer indices.
"""
import json, os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import truncnorm, norm

ROOT = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, ROOT)
import datapaths
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)

# ---------------- fixed model constants (all documented in MODEL.md) ----------------
ALPHA = 0.85            # PPR continuation; r = (1-alpha) q + alpha P^T r
K = 8                   # number of intents
H_BRANCH = 0.3          # share of latent quality variance that is branch-level (rest: Markov field)
PAY_MASS = {"none": 0.0, "lt_100": 1.0, "gte_100": 2.0}
ONCHAIN_MASS = {"0": 0.0, "1": 0.5, "2+": 1.0, "suppressed": 0.0}
SOCIAL_MASS = {"0": 0.0, "1": 0.1, "2+": 0.2, "suppressed": 0.0}
HIST_FROM_FACTS = {"1_5": 3, "6_20": 12, "gt_20": 30, "suppressed": 3}
FANOUT_CAP = 20         # honest sub-agent fanout cap (real fanout tail reaches 6,833)
DEPTH_CAP = 3           # honest sub-agent depth cap
RR_TARGET = 6.9         # measured one-hop payment risk ratio (coa SYNTHESIS)
Q_MU, Q_SIG = 0.25, 0.8  # quality = Phi(Q_MU + Q_SIG * Y)


def dump(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def load(name):
    p = os.path.join(OUT, name)
    if name == "calibration.json" and not os.path.exists(p):
        # published calibration (chi of the paper); calibrate.py rewrites out/calibration.json from the forest
        p = os.path.join(datapaths.CONFIGS, "calibration.json")
    with open(p) as f:
        return json.load(f)


# ---------------- data ----------------
def load_forest():
    n = pd.read_parquet(datapaths.forest_file("nodes_user.parquet"))
    e = pd.read_parquet(datapaths.forest_file("edges_invited_by.parquet"))
    idx = pd.Series(np.arange(len(n)), index=n.user_pid.values)
    child = idx.loc[e.child_pid.values].values
    parent = idx.loc[e.parent_pid.values].values
    N = len(n)
    par = -np.ones(N, int)
    par[child] = parent
    # depth and root
    depth = np.zeros(N, int); root = np.arange(N)
    order = []
    kids = [[] for _ in range(N)]
    for c, p in zip(child, parent):
        kids[p].append(c)
    stack = [i for i in range(N) if par[i] < 0]
    while stack:
        i = stack.pop(); order.append(i)
        for c in kids[i]:
            depth[c] = depth[i] + 1; root[c] = root[i]; stack.append(c)
    order = np.array(order)
    fan = np.bincount(parent, minlength=N)
    tsize = np.bincount(root, minlength=N)[root]
    # branch: whole tree if tree < 200 nodes, else depth-1 subtree (root alone)
    d1 = np.arange(N)
    for i in order:
        if depth[i] >= 2:
            d1[i] = d1[par[i]]
    branch = np.where(tsize < 200, root, d1)
    _, branch = np.unique(branch, return_inverse=True)
    attrs = n.drop(columns=["user_pid"]).reset_index(drop=True)
    depth_idx = {d: np.nonzero(depth == d)[0] for d in range(depth.max() + 1)}
    return dict(depth_idx=depth_idx, N=N, child=child, parent=parent, par=par, depth=depth, root=root,
                fan=fan, branch=branch, attrs=attrs, order=order)


def impute_fees(F, rng):
    """Suppressed fees imputed from observed tier x join_period distribution (fallback tier, then global)."""
    a = F["attrs"]
    fees = a.fees.values.copy()
    obs = fees != "suppressed"
    cats = np.array(["none", "lt_100", "gte_100"])
    glob = pd.Series(fees[obs]).value_counts(normalize=True).reindex(cats).fillna(0).values
    for (t, j), g in a[~obs].groupby(["tier", "join_period"]):
        cell = a[obs & (a.tier.values == t) & (a.join_period.values == j)]
        if len(cell) < 5:
            cell = a[obs & (a.tier.values == t)]
        pr = cell.fees.value_counts(normalize=True).reindex(cats).fillna(0).values if len(cell) >= 5 else glob
        fees[g.index.values] = rng.choice(cats, size=len(g), p=pr / pr.sum())
    return fees


def one_hop_rr(paid, child, parent, mask=None):
    m = np.ones(len(child), bool) if mask is None else mask
    pp = paid[parent][m]; pc = paid[child][m]
    return pc[pp].mean() / pc[~pp].mean(), int(pp.sum()), int((~pp).sum())


# ---------------- latent quality ----------------
# Y = sqrt(h) B_branch + sqrt(1-h) M,  M a Gaussian Markov field on the real forest (edge corr RHO_M),
# payment latent Z = lam Y + sqrt(1-lam^2) nu, observed bucket = thresholds of Z.
RHO_M = 0.9


def sim_latent(F, lam, rng, h=H_BRANCH):
    N = F["N"]; nb = F["branch"].max() + 1
    B = rng.standard_normal(nb)
    M = rng.standard_normal(N)
    eps = rng.standard_normal(N)
    for d in range(1, F["depth"].max() + 1):
        ix = F["depth_idx"][d]
        M[ix] = RHO_M * M[F["par"][ix]] + np.sqrt(1 - RHO_M ** 2) * eps[ix]
    Y = np.sqrt(h) * B[F["branch"]] + np.sqrt(1 - h) * M
    Z = lam * Y + np.sqrt(1 - lam ** 2) * rng.standard_normal(N)
    return Y, Z


def phi_k(paid, F, k):
    """phi coefficient between a node's payment and its k-th ancestor's (all such pairs)."""
    anc = np.arange(F["N"])
    for _ in range(k):
        anc = np.where(anc >= 0, F["par"][np.maximum(anc, 0)], -1)
        anc[anc < 0] = -1
    m = anc >= 0
    a = paid[anc[m]].astype(float); b = paid[m].astype(float)
    return float(np.corrcoef(a, b)[0, 1])


def calibrate_lambda(F, paid_rate, rng, target=None, h=H_BRANCH, reps=30):
    """Bisection on lam so that simulated one-hop payment RR along real edges matches target.
    Common random numbers: the same (Y, nu) draws are reused for every lam, so RR(lam) is a
    deterministic monotone function; RR is pooled over reps (single draws are noisy because a
    few hubs carry thousands of edges)."""
    target = RR_TARGET if target is None else target
    t = norm.ppf(1 - paid_rate)
    draws = []
    for _ in range(reps):
        Y, _ = sim_latent(F, 0.0, rng, h)
        draws.append((Y, rng.standard_normal(F["N"])))
    def rr(lam):
        a1 = n1 = a0 = n0 = 0; v = []
        for Y, nu in draws:
            p = (lam * Y + np.sqrt(1 - lam ** 2) * nu) > t
            pp = p[F["parent"]]; pc = p[F["child"]]
            a1 += pc[pp].sum(); n1 += pp.sum(); a0 += pc[~pp].sum(); n0 += (~pp).sum()
            v.append(pc[pp].mean() / pc[~pp].mean())
        return float((a1 / n1) / (a0 / n0)), float(np.std(v))
    lo, hi = 0.05, 0.999
    trace = []
    r_hi = rr(hi); trace.append((hi, *r_hi))
    if r_hi[0] < target:
        return hi, r_hi, trace, False
    for _ in range(20):
        mid = (lo + hi) / 2
        r = rr(mid); trace.append((mid, *r))
        if r[0] < target: lo = mid
        else: hi = mid
    lam = (lo + hi) / 2
    return lam, rr(lam), trace, True


def sample_latent_given_fees(F, fees, lam, rng, h=H_BRANCH, sweeps=40):
    """Gibbs sampler for Y | observed (imputed) payment buckets under the generative model above."""
    N = F["N"]; br = F["branch"]; nb = br.max() + 1; par = F["par"]
    p_none = np.mean(fees == "none"); p_lt = np.mean(fees == "lt_100")
    t1, t2 = norm.ppf(p_none), norm.ppf(p_none + p_lt)
    lo = np.where(fees == "none", -np.inf, np.where(fees == "lt_100", t1, t2))
    hi = np.where(fees == "none", t1, np.where(fees == "lt_100", t2, np.inf))
    sz2 = 1 - lam ** 2; sz = np.sqrt(sz2)
    a, b = lam * np.sqrt(h), lam * np.sqrt(1 - h)
    rho = RHO_M; v = 1 - rho ** 2
    isroot = par < 0
    nkid = np.bincount(par[~isroot], minlength=N)
    cnt = np.bincount(br, minlength=nb)
    parity = F["depth"] % 2
    B = np.zeros(nb); M = np.zeros(N)
    for _ in range(sweeps):
        mu = a * B[br] + b * M
        Z = truncnorm.rvs((lo - mu) / sz, (hi - mu) / sz, loc=mu, scale=sz, random_state=rng)
        for p in (0, 1):
            ix = np.nonzero(parity == p)[0]
            kidsum = np.bincount(par[~isroot], weights=M[~isroot], minlength=N)
            prec = np.where(isroot, 1.0, 1 / v) + nkid * rho ** 2 / v + b ** 2 / sz2
            mp = np.where(isroot, 0.0, rho * M[np.maximum(par, 0)] / v) + rho * kidsum / v \
                + b * (Z - a * B[br]) / sz2
            M[ix] = mp[ix] / prec[ix] + rng.standard_normal(len(ix)) / np.sqrt(prec[ix])
        s = np.bincount(br, weights=Z - b * M, minlength=nb)
        bp = 1 + cnt * a ** 2 / sz2
        B = (a * s / sz2) / bp + rng.standard_normal(nb) / np.sqrt(bp)
    return np.sqrt(h) * B[br] + np.sqrt(1 - h) * M


def quality_from_latent(Y):
    return norm.cdf(Q_MU + Q_SIG * Y)


# ---------------- tastes ----------------
def tastes_for(branch_ids, centers, rng):
    a = 20 * centers[branch_ids] + 0.05
    g = rng.gamma(a)
    return g / g.sum(1, keepdims=True)


def claims_skill(theta):
    claims = theta >= 0.2
    claims[np.arange(len(theta)), theta.argmax(1)] = True
    skill = theta / theta.max(1, keepdims=True)
    return claims, skill


# ---------------- delegation (sub-agents) ----------------
def rule_mult(rule, w, F_, h):
    """Total seed mass of a spawned tree (root mass 1) with fanout F_ and depth h; root included."""
    if rule == "a":
        return sum((F_ * w) ** g for g in range(h + 1))
    if rule == "b":
        return sum(w ** g for g in range(h + 1))
    if rule == "c":
        return sum(w ** g for g in range(min(h, 2) + 1))
    if rule == "none":
        return 1.0
    raise ValueError(rule)


def spawn_honest(F, rng, mass, rule, w):
    """Honest principals spawn sub-agent trees. Fanout drawn from the real out-degree distribution
    (capped at FANOUT_CAP), depth from the real depth distribution of descendants (capped at DEPTH_CAP).
    Returns arrays: sub_parent (agent index, principals are 0..N-1), sub_owner (principal), sub_mass."""
    N = F["N"]
    fan_pool = np.minimum(F["fan"], FANOUT_CAP)            # includes zeros (91% of people)
    # max depth of a tree below an inviter: use real distribution of node depths among non-roots
    dpool = np.minimum(F["depth"][F["depth"] > 0], DEPTH_CAP)
    sub_parent, sub_owner, sub_mass, sub_gen = [], [], [], []
    nxt = N
    f0 = rng.choice(fan_pool, size=N)
    hmax = rng.choice(dpool, size=N)
    for i in np.nonzero(f0 > 0)[0]:
        frontier = [(i, mass[i], f0[i], 0)]
        while frontier:
            new = []
            for (a, m, f, g) in frontier:
                if f == 0 or g >= hmax[i]:
                    continue
                for _ in range(f):
                    if rule == "a":
                        mm = mass[i] * w ** (g + 1)
                    else:
                        mm = w * m / f
                        if rule == "c" and g + 1 > 2:
                            mm = 0.0
                    sub_parent.append(a); sub_owner.append(i); sub_mass.append(mm); sub_gen.append(g + 1)
                    new.append((nxt, mm, int(rng.choice(fan_pool)), g + 1)); nxt += 1
            frontier = new
    return (np.array(sub_parent, int), np.array(sub_owner, int), np.array(sub_mass, float),
            np.array(sub_gen, int))


# ---------------- PPR ----------------
def build_W(n, src, dst, wt):
    m = (src != dst) & (wt > 0)
    W = sp.csr_matrix((wt[m], (src[m], dst[m])), shape=(n, n))
    W.sum_duplicates()
    return W


def ppr(W, Q, alpha=ALPHA, r0=None, tol=1e-6, maxit=150):
    """r = (1-alpha) Q + alpha P^T r, P = row-normalised W; dangling rows drop mass (substochastic)."""
    rs = np.asarray(W.sum(1)).ravel()
    inv = np.where(rs > 0, 1 / np.maximum(rs, 1e-300), 0.0)
    WT = W.T.tocsr()
    Q = np.asarray(Q, float)
    r = (1 - alpha) * Q if r0 is None else r0.copy()
    base = (1 - alpha) * Q
    scale = max(np.abs(base).max(), 1e-300)
    for it in range(maxit):
        rn = base + alpha * (WT @ (r * inv[:, None] if r.ndim == 2 else r * inv))
        if np.abs(rn - r).max() < tol * scale:
            r = rn; break
        r = rn
    return r


def boot_ci(x, nb=2000, rng=None):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    rng = rng or np.random.default_rng(0)
    bs = rng.choice(x, size=(nb, len(x))).mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
