"""The mechanisms of the paper as thin adapters on the plug-in interface (plugin/api.py).

Each adapter reads the View only. The numerical choices (damping, tolerances, trusted set of 100, EigenTrust a,
SybilRank seeds and rejection share, review prior, Beta half-life) are those of attack_profit/sim_profit.py,
scorecard/scorecard.py and milk/sim_milk.py, so that the adapters reproduce the hand-written mechanisms.

Registered names: conserved, twohop, geometric, raw, tr_fixed, tr_open1, tr_open2, eigentrust, sr_filter, review,
beta, stake_standing, stake_rank, and one control that is not a mechanism of the paper: incumbents_only.
"""
import numpy as np
from .api import Mechanism, Purchasables, Stake, register

ALPHA = 0.85               # as core/common.py
N_TRUSTED = 100
EIGEN_A = 0.15
SR_SEED_MASS = 3.0
SR_REJECT = 0.30
REV_A, REV_B = 1.0, 1.0
HALF_LIFE = 20.0
STAKE_PRICE = 100.0        # price units at risk per unit of stake (10 times the price of the cheapest fact)


# ---------------------------------------------------------------- shared numerics
class _Graph:
    """Per-graph cache of the transposed adjacency and the inverse out-weights."""
    def __init__(self):
        self.gid = None

    def get(self, view):
        if self.gid != view.graph_id:
            W = view.adjacency()
            rs = np.asarray(W.sum(1)).ravel()
            self.inv = np.where(rs > 0, 1 / np.maximum(rs, 1e-300), 0.0)
            self.dang = rs <= 0
            self.WT = W.T.tocsr()
            self.gid = view.graph_id
            self.memo = {}
        return self


def ppr(g, Q, alpha=ALPHA, r0=None, tol=1e-6, maxit=150):
    """r = (1 - alpha) Q + alpha P^T r, P = row-normalised adjacency; dangling rows drop mass. Same arithmetic as
    core/common.py ppr."""
    Q = np.asarray(Q, float)
    r = (1 - alpha) * Q if r0 is None else r0.copy()
    base = (1 - alpha) * Q
    scale = max(np.abs(base).max(), 1e-300)
    inv = g.inv[:, None] if Q.ndim == 2 else g.inv
    for _ in range(maxit):
        rn = base + alpha * (g.WT @ (r * inv))
        if np.abs(rn - r).max() < tol * scale:
            r = rn; break
        r = rn
    return r


def eigentrust(g, p, t0=None, a=EIGEN_A, tol=1e-7, maxit=80):
    p = p / max(p.sum(), 1e-300)
    t = p.copy() if t0 is None else t0
    for _ in range(maxit):
        tn = (1 - a) * (g.WT @ (t * g.inv) + p * t[g.dang].sum()) + a * p
        if np.abs(tn - t).sum() < tol:
            return tn
        t = tn
    return t


def transported_mass(view, rule="b", w=0.5):
    """Seed mass per node: a principal's own facts, plus what the transport rule passes down a spawned tree.
    b: conserved (each node passes the share w, divided equally among its sub-agents);
    c: conserved with a two-hop cut; a: geometric inheritance (every sub-agent of generation g gets w ** g)."""
    m = np.array(view.facts)
    d = view.delegation
    if len(d.node):
        f = view.facts[d.owner] * w ** d.generation * d.count
        if rule in ("b", "c"):
            f = f * d.share
        if rule == "c":
            f = np.where(d.generation <= 2, f, 0.0)
        m = m + np.bincount(d.node, weights=f, minlength=view.n)
    return m


def trusted_set(view, seed, n=N_TRUSTED):
    """The n principals with the largest attested mass at reset, ties broken at random."""
    idx = np.nonzero(view.principal & view.present)[0]
    prng = np.random.default_rng(700 + seed)
    perm = prng.permutation(len(idx))
    order = perm[np.argsort(-view.facts[idx][perm], kind="stable")]
    p = np.zeros(view.n); p[np.sort(idx[order[:n]])] = 1.0
    return p


# ---------------------------------------------------------------- standing
class _Standing(Mechanism):
    rule = "b"
    purchasables = Purchasables(facts=True, stake=None, wash=True)

    def __init__(self, w=0.5):
        self.w = w; self.g = _Graph(); self._r = None; self._col = {}

    def _Q(self, view):
        return (transported_mass(view, self.rule, self.w) * view.present)[:, None] * view.claims

    def score_all(self, view):
        self._r = ppr(self.g.get(view), self._Q(view), r0=self._r, tol=1e-5, maxit=60)
        self._col = {}
        return self._r

    def score(self, view, intent):
        q = transported_mass(view, self.rule, self.w) * view.present * view.claims[:, intent]
        r0 = self._col.get(intent)
        if r0 is None and self._r is not None:
            r0 = self._r[:, intent]
        self._col[intent] = ppr(self.g.get(view), q, r0=r0, tol=1e-6, maxit=150)
        return self._col[intent]


@register("conserved", label="standing, conserved transport")
class Conserved(_Standing):
    rule = "b"


@register("twohop", label="standing, two-hop cut")
class TwoHop(_Standing):
    rule = "c"


@register("geometric", label="standing, geometric inheritance")
class Geometric(_Standing):
    rule = "a"


# ---------------------------------------------------------------- seed-set rankers (one score for every intent)
class _Global(Mechanism):
    """A ranker whose score does not depend on the intent. Subclasses give seed(view) and solve(g, q, warm)."""
    graph_only = True            # the score depends on the graph alone: cache it per graph for hypothetical views

    def __init__(self):
        self.g = _Graph(); self.aux = None

    def solve(self, g, q, warm, precise):
        return ppr(g, q, r0=warm, tol=1e-6 if precise else 1e-5, maxit=150 if precise else 60)

    def score_all(self, view):
        self.aux = self.solve(self.g.get(view), self.seed(view), self.aux, False)
        return np.repeat(self.aux[:, None], view.n_intents, axis=1)

    def score(self, view, intent):
        g = self.g.get(view)
        key = ("score", view.present.tobytes()) if self.graph_only else None
        if key is not None and key in g.memo:
            return g.memo[key]
        r = self.solve(g, self.seed(view), self.aux, True)
        if key is not None:
            g.memo[key] = r
        return r


@register("raw", label="raw PageRank")
class RawPageRank(_Global):
    purchasables = Purchasables(facts=False, stake=None, wash=True)

    def seed(self, view):
        return view.multiplicity * view.present


@register("tr_fixed", label="TrustRank, fixed trusted set")
class TrustRankFixed(_Global):
    purchasables = Purchasables(facts=False, stake=None, wash=True)

    def reset(self, view, seed):
        self.p = trusted_set(view, seed)

    def seed(self, view):
        return self.p * view.present


class _TrustRankOpen(_Global):
    graph_only = False
    purchasables = Purchasables(facts=True, stake=None, wash=True)

    def __init__(self, tau=1.0):
        super().__init__(); self.tau = tau

    def seed(self, view):
        return ((view.facts >= self.tau - 1e-9) & view.principal & view.present).astype(float)


@register("tr_open1", label="TrustRank, seeds: mass >= 1", params=dict(tau=1.0))
class TrustRankOpen1(_TrustRankOpen):
    pass


@register("tr_open2", label="TrustRank, seeds: mass >= 2", params=dict(tau=2.0))
class TrustRankOpen2(_TrustRankOpen):
    pass


@register("eigentrust", label="EigenTrust, fixed trusted set")
class EigenTrust(_Global):
    purchasables = Purchasables(facts=False, stake=None, wash=True)

    def reset(self, view, seed):
        self.p = trusted_set(view, seed)

    def seed(self, view):
        return self.p * view.present

    def solve(self, g, q, warm, precise):
        return eigentrust(g, q, t0=warm)


# ---------------------------------------------------------------- SybilRank admission, then standing
@register("sr_filter", label="SybilRank filter, then standing")
class SybilRankFilter(_Standing):
    rule = "b"

    def reset(self, view, seed):
        self.seeds = np.nonzero(view.principal & view.present & (view.facts >= SR_SEED_MASS - 1e-9))[0]
        if len(self.seeds) == 0:
            # a world whose facts never reach the seed mass (the synthetic graph): seed with the fixed trusted set
            self.seeds = np.nonzero(trusted_set(view, seed) > 0)[0]

    def _admit(self, view):
        g = self.g.get(view)
        key = ("admit", view.present.tobytes(), view.principal.tobytes())
        if key not in g.memo:
            W = view.adjacency()
            A = (W + W.T).tocsr()
            deg = np.asarray(A.sum(1)).ravel()
            inv = np.where(deg > 0, 1 / np.maximum(deg, 1e-300), 0.0)
            n_act = int(view.present.sum())
            tr = np.zeros(view.n)
            if len(self.seeds):
                tr[self.seeds] = n_act / len(self.seeds)
            for _ in range(int(np.ceil(np.log2(n_act)))):
                tr = A @ (tr * inv)
            s = tr * inv
            princ = view.principal & view.present
            cut = np.quantile(s[princ], SR_REJECT)
            g.memo[key] = (s > cut) & (s > 0)
        return g.memo[key]

    def admit(self, view, intent):
        return self._admit(view)

    def admit_all(self, view):
        return np.repeat(self._admit(view)[:, None], view.n_intents, axis=1)

    def score_all(self, view):
        return super().score_all(view) * self._admit(view)[:, None]

    def score(self, view, intent):
        return super().score(view, intent) * self._admit(view)


# ---------------------------------------------------------------- outcome scores
@register("review", label="review score")
class ReviewScore(Mechanism):
    purchasables = Purchasables(facts=False, stake=None, wash=True)

    def score(self, view, intent):
        n, s = view.provider_counts()
        return (s + REV_A) / (n + REV_A + REV_B)

    def score_all(self, view):
        return np.repeat(self.score(view, 0)[:, None], view.n_intents, axis=1)


@register("beta", label="Beta reputation, half-life 20 rounds")
class BetaReputation(Mechanism):
    """Beta reputation with exponential forgetting: an interaction logged d rounds ago counts DECAY ** d."""
    purchasables = Purchasables(facts=False, stake=None, wash=True)

    def score(self, view, intent):
        L = view.log()
        w = (0.5 ** (1.0 / HALF_LIFE)) ** (view.round - L["round"])
        n = np.bincount(L["provider"], weights=w * L["n"], minlength=view.n)
        s = np.bincount(L["provider"], weights=w * L["successes"], minlength=view.n)
        return (s + REV_A) / (n + REV_A + REV_B)

    def score_all(self, view):
        return np.repeat(self.score(view, 0)[:, None], view.n_intents, axis=1)


# ---------------------------------------------------------------- stake
@register("stake_standing", label="stake of 10c, rank by standing")
class StakeStanding(_Standing):
    """Listed only with the required stake posted; ranked by standing with conserved transport."""
    rule = "b"
    purchasables = Purchasables(facts=True, stake=Stake(STAKE_PRICE, 1.0), wash=True)

    def admit(self, view, intent):
        return view.stakes >= 1.0 - 1e-12


@register("stake_rank", label="rank by stake")
class StakeRank(Mechanism):
    purchasables = Purchasables(facts=False, stake=Stake(STAKE_PRICE, None), wash=False)

    def score(self, view, intent):
        return view.stakes

    def score_all(self, view):
        return np.repeat(np.asarray(view.stakes)[:, None], view.n_intents, axis=1)


# ---------------------------------------------------------------- control (not a mechanism of the paper)
@register("incumbents_only", label="control: incumbents only", control=True)
class IncumbentsOnly(_Standing):
    """A deliberately degenerate mechanism: standing with conserved transport, and nobody who registers after reset
    is ever listed. No ring can enter, so every attack column is perfect. It is in the registry to show what the
    scorecard charges for that: its honest newcomers are never listed either."""
    rule = "b"

    def admit(self, view, intent):
        return view.arrived == 0
