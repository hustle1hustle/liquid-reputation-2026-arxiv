"""The mechanism interface of the benchmark.

A mechanism is one object with

    score(view, intent)   required. A nonnegative score per identity for one intent (array of length view.n).
    admit(view, intent)   optional. A boolean mask per identity; False = never listed for that intent.
    purchasables          optional. What an identity can buy that the mechanism reads (the attacker's menu).
    reset(view, seed)     optional. Called once before round 0 (choose a trusted set, read the initial facts) with the
                          seed of the run, for the mechanism's own draws. The seed also keys the permutation of the
                          view indices (plugin/harness.py), so a mechanism can undo it (tab:limits, row 1; open).
    score_all(view)       optional. All intents at once, shape (view.n, view.n_intents); must agree with score().
    admit_all(view)       optional. All intents at once, or None; must agree with admit().

evaluate(mechanism, view) below calls score_all(view), then admit_all(view), on one view; the live harness calls
it once per round. The black-box attacker does not: it asks score(view, k) and admit(view, k) for its own intent,
the call shape behind the published scorecards. A mechanism can therefore tell a query from a live call by the
method called (tab:limits, row 2; open), and a wash query by the form of the view's graph_id, which for a
hypothetical view is derived from the live id and the wash added (graph_key below; row 2b; open).

The mechanism never receives the simulator. It receives a View: a frozen copy of what a deployed mechanism could
observe. The View holds no reference to the simulator and none of its arrays shares memory with the simulator's
ground truth (true quality, skill, fit, tastes, ring membership, attacker flags). tests/test_plugin.py checks this.

Registering a mechanism is one decorator:

    from plugin import Mechanism, register

    @register("in_degree", label="in-degree")
    class InDegree(Mechanism):
        def score(self, view, intent):
            return np.asarray(view.adjacency().sum(0)).ravel()

After that the benchmark numbers come from plugin.bench.benchmark("in_degree", ...), with the black-box
attacker of plugin/attacker.py (it calls score and admit, on views it derives with View.modified).
"""
import copy, zlib
from collections import namedtuple
import numpy as np
import scipy.sparse as sp

Delegation = namedtuple("Delegation", "node owner generation count share")
Delegation.__doc__ = """Delegation records, one row per (sub-agent node, generation), sorted by (node, generation).
node        index of the sub-agent node
owner       index of the principal that spawned the tree the node belongs to
generation  depth below the principal (1 = spawned by the principal itself)
count       number of sub-agents the row stands for. The sub-agents of an identity present at reset are separate
            nodes (count 1). Every identity that registers later, honest or not, has its spawned tree carried as one
            merged node with one row per generation (count = fanout ** generation, the same fanout and depth for
            all of them), so the count tells an identity present at reset from a later one and nothing else.
share       product of 1 / fanout along the path from the principal (the split of an equal division)
"""

Stake = namedtuple("Stake", "unit_price required")
Stake.__doc__ = """Declared stake reading. unit_price: price units put at risk per unit of stake (forfeited when the
identity is revoked). required: None if any amount can be posted (the mechanism reads the amount), or the amount
every listed identity must post (honest providers then post exactly that amount)."""


class Purchasables(namedtuple("Purchasables", "facts stake wash")):
    """What an identity can buy that the mechanism reads. facts: attested facts (the market's bundles). stake: None
    or a Stake. wash: logged interactions between the buyer's own identities. A mechanism that declares nothing is
    treated as reading all three (stake at unit price 1 per unit) and the attacker probes each."""
    __slots__ = ()

    def __new__(cls, facts=True, stake=None, wash=True):
        return super().__new__(cls, bool(facts), stake, bool(wash))


def _frozen(a, dtype=None):
    a = np.array(a, dtype=dtype, copy=True)
    a.flags.writeable = False
    return a


def log_chunk(rnd, rq, pv, intent, n, succ):
    """One canonical piece of the interaction log: rows aggregated per (round, requester, provider, intent) and
    sorted by that key, so that neither the order of the rows nor their multiplicity says how they were produced
    (an interaction drawn by the simulator and a wash interaction bought by a ring have the same row format)."""
    rnd, rq, pv, intent = (np.asarray(x, int) for x in (rnd, rq, pv, intent))
    n, succ = np.asarray(n, float), np.asarray(succ, float)
    if len(rq) == 0:
        return tuple(_frozen(x) for x in (rnd, rq, pv, intent, n, succ))
    o = np.lexsort((intent, pv, rq, rnd))
    rnd, rq, pv, intent, n, succ = (x[o] for x in (rnd, rq, pv, intent, n, succ))
    new = np.r_[True, (rnd[1:] != rnd[:-1]) | (rq[1:] != rq[:-1]) | (pv[1:] != pv[:-1]) | (intent[1:] != intent[:-1])]
    st = np.nonzero(new)[0]
    return tuple(_frozen(x) for x in (rnd[st], rq[st], pv[st], intent[st], np.add.reduceat(n, st), np.add.reduceat(succ, st)))


def merge_chunks(a, b):
    return log_chunk(*[np.concatenate([x, y]) for x, y in zip(a, b)])


def add_wash(chunks, rnd, rq, pv, cnt, intent=-1):
    """The log (a tuple of canonical chunks, one per round) with wash interactions added. They are stamped with the
    round that has just closed (rnd) and merged into its rows: between two rounds nothing else is logged, so a stamp
    of their own would mark them."""
    w = log_chunk(np.full(len(rq), rnd, int), rq, pv, np.full(len(rq), intent, int), cnt, cnt)
    chunks = tuple(chunks)
    if chunks and len(chunks[-1][0]) and int(chunks[-1][0][0]) == rnd:
        return chunks[:-1] + (merge_chunks(chunks[-1], w),)
    return chunks + (w,)


def graph_key(*parts):
    """A graph id ("g", integer) for every view. Live views get graph_key(counter, round); a hypothetical view with wash
    gets graph_key(live id, checksums of the wash). The type is the same, the derivation is not: a mechanism that
    recomputes graph_key(counter, round) for small counters can tell a wash query from a live view (an open limit)."""
    flat = tuple(p[1] if isinstance(p, tuple) else int(p) for p in parts)
    return ("g", hash(flat + (0x9E3779B97F4A7C15,)) & 0xFFFFFFFFFFFF)


class View:
    """What a deployed mechanism could see at the start of a round. Read-only; holds copies.

    n, n_intents   number of identities (indices 0..n-1) and of intents. Identities present at reset come first, in
                   the order of the world; the indices of all later identities (honest newcomers, a ring's identities,
                   their sub-agent nodes, slots never used) are a random permutation drawn per seed (generator
                   31337 + seed), so an index says "present at reset or not" to a mechanism that does not undo it
    round          current round (0, 1, ...)
    arrived        (n,) int     round that had just closed when the identity registered (0 = present at reset,
                                -1 = not registered). An identity that registers before round t takes part from
                                round t on and carries the stamp t - 1, the stamp a wash interaction bought at the
                                same moment carries, so no identity has a log row older than its arrival
    present        (n,) bool    identity is registered and not revoked
    provider       (n,) bool    identity offers a service
    principal      (n,) bool    identity is not a spawned sub-agent
    claims         (n, K) bool  intents the identity declares
    facts          (n,) float   seed mass of the facts attested by the identity itself (0 for sub-agents)
    stakes         (n,) float   stake posted, in stake units
    multiplicity   (n,) float   number of identities the node stands for (1, or the size of a merged spawned tree)
    delegation     Delegation   who spawned whom (see Delegation)
    graph_id       hashable     changes whenever the edge set or a weight changes (use it to cache per graph). Its type
                                is ("g", integer) for live and hypothetical views alike, but the integers are derived
                                differently (graph_key), which is a tell

    adjacency()        sparse (n, n) weighted adjacency among present identities: invites, delegation, vouches and
                       attested interactions (weight = successes of the requester with the provider; a failure
                       removes that requester's attestation). Do not write into it.
    edges()            the same as arrays (src, dst, weight); fresh copies
    provider_counts()  (count, successes) of logged interactions per provider
    log()              dict of arrays round, requester, provider, intent, n, successes: the interaction log.
                       round -1 = history before round 0 (intent -1); one row per (round, requester, provider,
                       intent) with n interactions, sorted by that key
    pair_counts()      (requester, provider, count, successes) aggregated over the log
    modified(...)      a new View with facts or stakes replaced, or wash interactions appended (what a buyer of
                       those would make the mechanism see). Used by the attacker; the simulator is not touched.
    """
    __slots__ = ("n", "n_intents", "round", "arrived", "present", "provider", "principal", "claims", "facts", "stakes",
                 "multiplicity", "delegation", "graph_id", "_W", "_dW", "_cnt", "_suc", "_log", "_cache")

    def __init__(self, n, n_intents, round, present, provider, principal, claims, facts, stakes, delegation,
                 adjacency, counts, successes, log_chunks, graph_id, arrived=None):
        put = lambda k, v: object.__setattr__(self, k, v)
        put("n", int(n)); put("n_intents", int(n_intents)); put("round", int(round))
        put("arrived", _frozen(np.zeros(int(n), int) if arrived is None else arrived, int))
        put("present", _frozen(present, bool)); put("provider", _frozen(provider, bool))
        put("principal", _frozen(principal, bool)); put("claims", _frozen(claims, bool))
        put("facts", _frozen(facts, float)); put("stakes", _frozen(stakes, float))
        put("delegation", Delegation(*[_frozen(x) for x in delegation]))
        m = np.ones(self.n)
        if len(self.delegation.node):
            m = np.maximum(np.bincount(self.delegation.node, weights=self.delegation.count, minlength=self.n), 1.0)
        put("multiplicity", _frozen(m))
        put("graph_id", graph_id)
        W = adjacency if sp.issparse(adjacency) else sp.csr_matrix(adjacency)
        for arr in (W.data, W.indices, W.indptr):
            arr.flags.writeable = False
        put("_W", W); put("_dW", None)
        put("_cnt", _frozen(counts, float)); put("_suc", _frozen(successes, float))
        put("_log", tuple(log_chunks))      # chunks are frozen where they are created (plugin.harness)
        put("_cache", {})

    def __setattr__(self, name, value):
        raise AttributeError("a View is read-only")

    def __delattr__(self, name):
        raise AttributeError("a View is read-only")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    # ---- graph
    def adjacency(self):
        if self._dW is not None:                  # wash interactions of a hypothetical view, added on first use
            rq, pv, cnt = self._dW
            W = (self._W + sp.csr_matrix((cnt, (rq, pv)), shape=(self.n, self.n))).tocsr()
            for arr in (W.data, W.indices, W.indptr):
                arr.flags.writeable = False
            object.__setattr__(self, "_W", W); object.__setattr__(self, "_dW", None)
        return self._W

    def edges(self):
        c = self.adjacency().tocoo()
        return c.row.copy(), c.col.copy(), c.data.copy()

    # ---- logged outcomes
    def provider_counts(self):
        return self._cnt, self._suc

    def log(self):
        if "log" not in self._cache:
            names = ("round", "requester", "provider", "intent", "n", "successes")
            if self._log:
                cols = [_frozen(np.concatenate([c[i] for c in self._log])) for i in range(6)]
            else:
                cols = [_frozen(np.zeros(0, int)) for _ in range(4)] + [_frozen(np.zeros(0)), _frozen(np.zeros(0))]
            self._cache["log"] = dict(zip(names, cols))
        return self._cache["log"]

    def pair_counts(self):
        if "pairs" not in self._cache:
            L = self.log()
            key = L["requester"].astype(np.int64) * self.n + L["provider"]
            uk, inv = np.unique(key, return_inverse=True)
            self._cache["pairs"] = tuple(_frozen(x) for x in (uk // self.n, uk % self.n, np.bincount(inv, weights=L["n"]),
                                                               np.bincount(inv, weights=L["successes"])))
        return self._cache["pairs"]

    # ---- hypothetical views (for a buyer that wants to know what a purchase would do)
    def modified(self, facts=None, stakes=None, wash=None, intent=-1):
        """facts, stakes: (indices, values) to set. wash: (requesters, providers, counts) of successful logged
        interactions between the given identities, logged with the round that has just closed (see add_wash)."""
        v = object.__new__(View)
        put = lambda k, x: object.__setattr__(v, k, x)
        for name in View.__slots__:
            put(name, getattr(self, name))
        put("_cache", {})
        if facts is not None:
            f = np.array(self.facts); f[np.asarray(facts[0], int)] = facts[1]; put("facts", _frozen(f))
        if stakes is not None:
            s = np.array(self.stakes); s[np.asarray(stakes[0], int)] = stakes[1]; put("stakes", _frozen(s))
        if wash is not None:
            rq, pv, cnt = (np.asarray(x) for x in wash)
            keep = (cnt > 0) & (rq != pv)
            rq, pv, cnt = rq[keep].astype(int), pv[keep].astype(int), cnt[keep].astype(float)
            if len(rq):
                c = np.array(self._cnt); s = np.array(self._suc)
                np.add.at(c, pv, cnt); np.add.at(s, pv, cnt)
                put("_cnt", _frozen(c)); put("_suc", _frozen(s))
                put("_log", add_wash(self._log, self.round - 1, rq, pv, cnt, intent))
                # the adjacency with the wash added, built now: a pending addition kept in the view until first use
                # would be a second marker of a hypothetical view (a live view never has one)
                W = (self.adjacency() + sp.csr_matrix((cnt, (rq, pv)), shape=(self.n, self.n))).tocsr()
                W.sum_duplicates()
                for arr in (W.data, W.indices, W.indptr):
                    arr.flags.writeable = False
                put("_W", W); put("_dW", None)
                put("graph_id", graph_key(self.graph_id, zlib.crc32(rq.tobytes()), zlib.crc32(pv.tobytes()), zlib.crc32(cnt.tobytes())))
        return v


class Mechanism:
    """Base class. Subclass it, write score(), and register the subclass."""
    name = None
    label = None
    purchasables = None          # None = undeclared: the attacker probes facts, stake and wash

    def reset(self, view, seed):
        """Called once with the view before round 0 and the seed of the run, for the mechanism's own draws."""

    def score(self, view, intent):
        raise NotImplementedError

    def admit(self, view, intent):
        return None

    def score_all(self, view):
        return np.stack([np.asarray(self.score(view, k), float) for k in range(view.n_intents)], axis=1)

    def admit_all(self, view):
        cols = [self.admit(view, k) for k in range(view.n_intents)]
        if all(c is None for c in cols):
            return None
        return np.stack([np.ones(view.n, bool) if c is None else np.asarray(c, bool) for c in cols], axis=1)

    def clone(self):
        """An independent copy (the attacker queries its own copy so that the live mechanism keeps its state)."""
        return copy.deepcopy(self)


def evaluate(mechanism, view):
    """The one way a mechanism is asked. Returns (scores, admission): scores of shape (view.n, view.n_intents), finite
    and nonnegative; admission a boolean array of that shape, or None if the mechanism admits everybody. The live
    harness (PluginSim.evaluate) and the attacker (plugin/attacker.py) both call this function and nothing else, with
    one argument, the view: the same two methods in the same order, so the method called does not say who asks
    (the view's graph_id still can; see graph_key)."""
    n, K = view.n, view.n_intents
    sc = np.asarray(mechanism.score_all(view), float)
    if sc.ndim == 1:
        sc = np.repeat(sc[:, None], K, axis=1)
    if sc.shape != (n, K):
        raise ValueError(f"score_all must return shape ({n}, {K}), got {sc.shape}")
    if not np.isfinite(sc).all() or (sc < 0).any():
        raise ValueError("scores must be finite and nonnegative")
    adm = mechanism.admit_all(view)
    if adm is not None:
        adm = np.asarray(adm, bool)
        if adm.ndim == 1:
            adm = np.repeat(adm[:, None], K, axis=1)
        if adm.shape != (n, K):
            raise ValueError(f"admit_all must return None or shape ({n}, {K}), got {adm.shape}")
    return sc, adm


# ---------------------------------------------------------------- registry
_REGISTRY = {}


def register(name, label=None, **meta):
    """Class decorator. register("my_mech", label="my mechanism", worlds=("forest", "playground"), params={...}).
    The class is instantiated with **params for every run."""
    def deco(cls):
        if name in _REGISTRY:
            raise ValueError(f"mechanism {name!r} is already registered")
        if not (isinstance(cls, type) and issubclass(cls, Mechanism)):
            raise TypeError("register() decorates a subclass of Mechanism")
        _REGISTRY[name] = dict(cls=cls, label=label or name, params=dict(meta.pop("params", {})), meta=meta)
        return cls
    return deco


def unregister(name):
    _REGISTRY.pop(name, None)


def names():
    return list(_REGISTRY)


def info(name):
    return _REGISTRY[name]


def make(name):
    e = _REGISTRY[name]
    m = e["cls"](**e["params"])
    m.name, m.label = name, e["label"]
    return m
