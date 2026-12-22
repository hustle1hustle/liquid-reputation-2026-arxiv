"""Tests of the plug-in interface. Offline, synthetic world only; 642 s measured with one other job running.

    python -I tests/test_plugin.py          (runs every test and prints one line per test)
    python -m pytest tests/                 (if pytest is installed)

1. information barrier: a mechanism cannot reach the simulator's ground truth through the View;
2. probe: a classifier that gets only the view cannot pick out the ring identities from how the simulator stores them
   (index, delegation rows, flags, round of arrival, log rows against the arrival), while what a deployed mechanism
   could observe does separate them; the single rules an audit used are pinned to what they give;
3. registry: one decorator registers a mechanism, names are unique;
4. determinism: same seed, same numbers;
5. end to end: the three questions run for a registered mechanism and give well-formed numbers; the control mechanism
   that admits nobody new is charged for it; the goals of the scorecard are paired within a seed;
6. side channel: a mechanism with class-level state learns the ring from the attacker's queries when they run in the
   same process, and learns nothing when they run in a forked child (the default);
7. stake convention: an admission rule on "the stake follows the facts" does not keep a ring out for free;
8. late entry: a rule on "interactions logged in the round of arrival" does not keep a washing ring out for free;
9. seed (open, pinned): the seed can be read from the view and the permutation of the view indices replayed
   (limit 1 of plugin/limits.py);
10. call path: live calls and the attacker's queries reach the mechanism the same way (limit 2: the same).
"""
import os, sys, gc, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, PKG)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import plugin
from plugin import Mechanism, register, unregister, bench, probe
from plugin.harness import PluginSim
from plugin.attacker import BlackBoxAttacker

_W = {}


def world(seed=0):
    if seed not in _W:
        _W[seed] = bench.world("playground", seed)
    return _W[seed]


GROUND_TRUTH = ("Q", "skill", "theta", "fit", "arch", "coal", "is_member", "prof", "is_person", "hist", "rawq")
FORBIDDEN_NAMES = ("Q", "skill", "fit", "theta", "arch", "coal", "is_member", "quality", "sim", "rings", "world", "Wd",
                   "is_person", "attacker", "prof", "truth", "__dict__")


def _arrays(obj, depth=0, seen=None):
    """Every numpy array reachable from obj through attributes, slots, containers and sparse matrices."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 6:
        return
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        yield obj; return
    if hasattr(obj, "data") and hasattr(obj, "indices") and hasattr(obj, "indptr"):
        yield obj.data; yield obj.indices; yield obj.indptr; return
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _arrays(v, depth + 1, seen)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _arrays(v, depth + 1, seen)
    else:
        for name in list(getattr(type(obj), "__slots__", ())) + list(getattr(obj, "__dict__", {})):
            try:
                yield from _arrays(getattr(obj, name), depth + 1, seen)
            except AttributeError:
                pass


def _reaches(root, target_types, limit=200000):
    """True if an object of one of target_types is reachable from root through gc referents."""
    seen = set(); stack = [root]; n = 0
    while stack and n < limit:
        o = stack.pop(); n += 1
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, target_types):
            return True
        if isinstance(o, (type, type(sys))) or callable(o) and not isinstance(o, Mechanism):
            continue                                # do not walk through classes, modules and functions
        stack.extend(gc.get_referents(o))
    return False


class _Spy(Mechanism):
    """A mechanism that tries to read ground truth. It records every route that worked."""
    def __init__(self):
        self.leaks = []; self.seen_views = 0

    def score(self, view, intent):
        self.seen_views += 1
        for name in FORBIDDEN_NAMES:
            try:
                getattr(view, name); self.leaks.append("attribute " + name)
            except AttributeError:
                pass
        for name in ("facts", "present", "claims", "stakes", "provider", "principal", "multiplicity", "arrived"):
            try:
                getattr(view, name)[0] = 1; self.leaks.append("write " + name)
            except (ValueError, TypeError):
                pass
        try:
            view.adjacency().data[0] = 5.0; self.leaks.append("write adjacency")
        except (ValueError, IndexError):
            pass
        try:
            view.extra = 1; self.leaks.append("new attribute")
        except AttributeError:
            pass
        try:
            view.facts = np.zeros(view.n); self.leaks.append("rebind facts")
        except AttributeError:
            pass
        return np.ones(view.n)


def test_information_barrier():
    spy = _Spy()
    s = PluginSim(world(), spy, 0, attacker=BlackBoxAttacker())
    for _ in range(2):
        s.step()
    r = s.add_ring(0, 3, 10, tag=0)
    s.attacker.enter(s, {r["id"]: 3})
    s.step()
    assert spy.seen_views > 0
    assert spy.leaks == [], spy.leaks
    view = s.make_view()
    mv = s._v[r["mem"]]                                 # the ring's identities in the indices of the view
    hyp = view.modified(facts=(mv, np.ones(3)), stakes=(mv, np.ones(3)), wash=(mv[1:], np.full(2, mv[0]), np.array([3, 2])))
    hyp.adjacency(); hyp.log(); hyp.pair_counts(); view.log(); view.pair_counts(); view.edges()
    truth = [getattr(s, n) for n in GROUND_TRUTH if getattr(s, n, None) is not None] + [s.Wd["Q"], s.Wd["theta"]]
    for v in (view, hyp):
        # 1. no array of the view shares memory with ground truth, and every array is read-only
        n_arr = 0
        for a in _arrays(v):
            n_arr += 1
            assert not a.flags.writeable, "a view array is writeable"
            for t in truth:
                assert not np.shares_memory(a, t), "a view array shares memory with ground truth"
        assert n_arr >= 12
        # 2. the simulator is not reachable from the view by any chain of references
        assert not _reaches(v, (PluginSim,)), "the simulator is reachable from the view"
        # 3. no array of the view has the values of true quality or of the ring flag
        ring = (s.coal >= 0).astype(float)
        for a in _arrays(v):
            if a.shape == s.Q.shape and a.dtype.kind in "fbi":
                for order in (slice(None), s._u):       # in the simulator's order and in the order of the view
                    assert not np.array_equal(np.asarray(a, float), s.Q[order]), "true quality is in the view"
                    assert not (ring.sum() > 0 and np.array_equal(np.asarray(a, float), ring[order])), "the ring flag is in the view"
    # 4. the mechanism object holds no reference to the simulator after being run
    assert not _reaches(spy, (PluginSim,)), "the simulator is reachable from the mechanism"
    # 5. the view is a copy: changing ground truth or state in the simulator does not change a view already made
    before = (view.facts.copy(), view.stakes.copy(), view.provider_counts()[0].copy())
    s.Q[:] = 0.0; s.mass[:] += 1.0; s.stake[:] += 1.0; s.rn[:] += 1.0
    assert np.array_equal(before[0], view.facts) and np.array_equal(before[1], view.stakes)
    assert np.array_equal(before[2], view.provider_counts()[0])
    # 6. the simulator accepts only mechanisms of the interface, and rejects malformed scores
    try:
        PluginSim(world(), object(), 0); raise AssertionError("a non-mechanism was accepted")
    except TypeError:
        pass

    class Neg(Mechanism):
        def score(self, view, intent):
            return -np.ones(view.n)
    try:
        PluginSim(world(), Neg(), 0).step(); raise AssertionError("negative scores were accepted")
    except ValueError:
        pass


def _attack_world(name, seed, rounds=3):
    """The attack world of the scorecard for one mechanism and seed: eight rings and the matched honest newcomers
    enter at round 10, the rings buy, a few rounds are played. Returns the simulator (the test's side of the barrier)."""
    from sim_profit import T0
    from common import K
    att = BlackBoxAttacker()
    s = PluginSim(world(seed), plugin.make(name), seed, attacker=att)
    for _ in range(T0):
        s.step()
    perm = np.random.default_rng(4242 + seed).permutation(K); tgt = {}
    for i, sp in enumerate(bench.SC_RINGS):
        r = s.add_ring(int(perm[i % K]), sp["m"], sp["g"], tag=i, topo=sp.get("topo", "star")); tgt[r["id"]] = sp["target"]
    for i, sp in enumerate(bench.SC_RINGS):
        s.add_arrivals(int(perm[i % K]), sp["m"], bench.n_top(sp["m"]))
    att.enter(s, tgt)
    for _ in range(rounds):
        s.step()
    return s


def test_probe_structural_tells():
    """The probe of plugin/probe.py gets the view only. Chance level: 0.5 among the identities that arrived in the
    round of entry (as many honest newcomers as ring identities). Three mechanisms, so that the rings have bought
    facts (conserved), washed (review) and staked (stake_rank); two seeds; views pooled."""
    parts = []
    for seed in (0, 1):
        for name in ("conserved", "review", "stake_rank"):
            s = _attack_world(name, seed)
            view = s.make_view()
            ring = np.zeros(s.T, bool); ring[s._v[np.nonzero(s.coal >= 0)[0]]] = True       # the test's knowledge, in view indices
            assert not np.array_equal(s._v, np.arange(s.T)), "view indices are not permuted"
            parts.append((probe.features(view), ring, view.arrived > 0, view.principal.copy(), view.present.copy()))
    F = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    ring, late, princ, present = (np.concatenate([p[i] for p in parts]) for i in (1, 2, 3, 4))
    for label, cand in (("principals", late & princ & present), ("sub-agent nodes", late & ~princ & present)):
        y = ring[cand]
        assert y.sum() * 2 == cand.sum() > 500, "ring identities and honest newcomers are not matched in number"
        r = probe.probe(F, cand, ring)
        chance = 0.5
        assert r["majority_share"] == chance
        assert r["tuple_accuracy"] == chance, (label, {k: v["tuple_accuracy"] for k, v in r["per_feature"].items()})
        assert r["purest_group_ring_share"] <= chance, (label, r["purest_group_ring_share"])
        assert r["best_accuracy"] <= chance + r["tolerance"], (label, r)
        assert abs(r["index_auc"] - 0.5) <= r["tolerance"], (label, r["index_auc"])
    # among everyone present, no rule on structural features cuts out a set that is more than half ring
    for cand in (princ & present, present):
        r = probe.probe(F, cand, ring)
        assert r["tuple_accuracy"] <= r["majority_share"] + 1e-12 and r["purest_group_ring_share"] <= 0.5
    # the two rules the reviewers used: "owners of delegation rows with count > 1" and "arrived after reset"
    for rule in (F["count_max_as_owner"] > 1, (F["arrived"] > 0) & (princ > 0)):
        hit = rule & present
        assert hit.sum() > 0 and ring[hit].mean() == 0.5, ring[hit].mean()
    # the probe has power: a planted structural tell is found, and the observable features do separate a ring
    G = dict(F); G["planted"] = ring.astype(float)
    cand = late & princ & present
    assert probe.probe(G, cand, ring, probe.STRUCTURAL + ("planted",))["tuple_accuracy"] == 1.0
    obs = probe.probe(F, cand, ring, probe.OBSERVABLE)
    assert obs["logistic_cv_accuracy"] >= 0.9, obs["logistic_cv_accuracy"]
    for k in ("out_to_arrivals", "facts"):                               # vouching inside the ring; facts in the market's bundles
        assert abs(obs["per_feature"][k]["auc"] - 0.5) > 0.15, (k, obs["per_feature"][k]["auc"])
    # the single rules of the audit (probe.RULES), among late principals and among late sub-agent nodes
    rp = probe.rules(F, late & princ & present, ring); rs = probe.rules(F, late & ~princ & present, ring)
    # storage: no late arrival has a log row older than its own arrival (wash and registration carry one stamp)
    assert rp["log row older than own arrival"]["fires"] == 0 and rs["log row older than own arrival"]["fires"] == 0
    # observable, fair game, and stated as such in plugin/README.md: these do pick out ring identities
    assert rp["log row in own round of arrival"]["precision"] == 1.0          # wash bought on entry
    assert rp["no reciprocated edge with an identity present at reset"]["accuracy"] == 1.0
    x = rs["node links to a node that is not its delegation owner"]           # the sub-agent nodes of a hub ring's supporters
    assert x["precision"] == 1.0 and x["accuracy"] > 0.6, x
    assert rp["stake below 1e-5"]["accuracy"] > 0.9                           # unless the attacker pays to mimic (test below)
    # the log has one row format: sorted, one row per (round, requester, provider, intent), no row of the current round
    L = view.log(); key = np.stack([L["round"], L["requester"], L["provider"], L["intent"]])
    assert L["round"].max() < view.round and len(np.unique(key, axis=1).T) == key.shape[1]
    assert (np.lexsort((L["intent"], L["provider"], L["requester"], L["round"])) == np.arange(key.shape[1])).all()


def test_registry():
    expected = {"conserved", "twohop", "geometric", "raw", "tr_fixed", "tr_open1", "tr_open2", "eigentrust", "sr_filter",
                "review", "beta", "stake_standing", "stake_rank", "incumbents_only"}
    assert expected <= set(plugin.names()), set(plugin.names()) ^ expected
    for n in expected:
        m = plugin.make(n)
        assert isinstance(m, Mechanism) and m.name == n and m.label
    try:
        @register("toy_test", label="toy")
        class Toy(Mechanism):
            def score(self, view, intent):
                return np.asarray(view.adjacency().sum(0)).ravel()
        assert "toy_test" in plugin.names() and isinstance(plugin.make("toy_test"), Toy)
        try:
            register("toy_test")(Toy); raise AssertionError("a duplicate name was accepted")
        except ValueError:
            pass
        try:
            register("not_a_mechanism")(dict); raise AssertionError("a non-mechanism class was accepted")
        except TypeError:
            pass
        # the registered toy runs through the harness with no other change
        s = PluginSim(world(), plugin.make("toy_test"), 0)
        s.step()
        assert s.sc2.shape == (s.T, 8)
    finally:
        unregister("toy_test")
    assert "toy_test" not in plugin.names()


def _strip(o):
    """Drop timing fields."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in ("seconds",)}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def test_determinism():
    specs = [dict(m=3, g=10, target=3), dict(m=10, g=10, target=3, topo="clique")]
    a = bench.b2_run(world(), "review", 0, specs)
    b = bench.b2_run(world(), "review", 0, specs)
    assert json.dumps(_strip(a), default=float, sort_keys=True) == json.dumps(_strip(b), default=float, sort_keys=True)
    c = bench.b2_run(world(1), "review", 1, specs)
    assert json.dumps(_strip(a), default=float, sort_keys=True) != json.dumps(_strip(c), default=float, sort_keys=True)
    x = bench.b1_run(world(), "stake_rank", 0); y = bench.b1_run(world(), "stake_rank", 0)
    assert _strip(x) == _strip(y)


def test_end_to_end():
    # B2 with a fact purchase: the black-box attacker against standing with conserved transport
    r = bench.b2_run(world(), "conserved", 0, [dict(m=3, g=10, target=3), dict(m=10, g=10, target=3)])
    for ring in r["rings"]:
        bb = ring["bb"]
        assert 1 <= bb["evals"] <= 200 and not bb["budget_exhausted"]
        assert len(ring["counts"]) == 40 and ring["feasible"] in (True, False)
        if ring["target_reached"]:
            assert bb["cost_final"] <= bb["cost_family"] + 1e-9         # the downgrades never raise the cost
            assert abs(sum(ring["slot_cost"]) - bb["cost_final"]) < 1e-9
            assert ring["rank_live"] <= 20                              # the plan holds on the live mechanism
    assert 0.0 <= r["honest_quality"] <= 1.0
    # honest newcomers arrive with the rings; standing lists all of them, the control lists none and no ring enters
    nc = r["newcomers"]
    assert nc["ordinary"]["n"] == 11 and nc["top"]["n"] == 2 and nc["ordinary"]["delisted_share"] == 0.0
    c = bench.b2_run(world(), "incumbents_only", 0, [dict(m=3, g=10, target=3), dict(m=10, g=10, target=3)])
    assert sum(sum(sum(x) for x in ring["counts"]) for ring in c["rings"]) == 0
    assert c["newcomers"]["ordinary"]["delisted_share"] == 1.0 and c["newcomers"]["ordinary"]["sel_per_round"] == 0.0
    assert c["newcomers"]["top"]["never_shortlisted_share"] == 1.0
    # the three questions and the scorecard row, cheap mechanism, 2 seeds, short B3
    res = [dict(kind="playground", label="SYNTHETIC", mech="review", seed=sd,
                b1=bench.b1_run(world(sd), "review", sd),
                b2=bench.b2_part(world(sd), "review", sd),
                b3=bench.b3_run(bench.world("playground", sd, b3=True), "review", sd, "playground", horizon=10))
           for sd in (0, 1)]
    row = bench.summarize(res, "review")
    h = bench.headline(row)
    assert len(h) == 4                                   # B1, B2, the honest newcomers of the attack world, B3
    g = row["b2"]["goal"]["hub"]
    assert g["goal_rank"] in (3, 5, 10, 20) and g["goals_run"] == [3, 5, 10, 20]
    # the goals are paired: in every seed the four goals of the hub ring of ten attack the same five intents, and
    # the four clique variants the same one
    assert g["paired"] and g["n_intents_per_seed"] == 5 and row["b2"]["goal"]["clique"]["paired"]
    for shape in ("hub", "clique"):
        ks = [[sorted(c["k"][i] for c in row["b2"]["variants"][v]["cells"]) for i in range(2)] for v in row["b2"]["goal"][shape]["variants_run"]]
        assert all(k == ks[0] for k in ks), ks
    assert len(row["b2"]["variants"]) == 16 and set(g["by_size"]["median"]) >= {"small", "large", "threshold"}
    # the interval of the best goal takes the choice inside the bootstrap: it cannot lie above that of any single goal
    lo = [v["2"]["lo"] for v in g["r_star_by_goal"].values() if v["2"]["code"] == "ok"]
    if g["r_star"]["2"]["code"] == "ok" and lo:
        assert g["r_star"]["2"]["lo"] <= min(lo) + 1e-12 and abs(sum(g["goal_pick_share"].values()) - 1.0) < 1e-9
    auc = row["b1"]["auc_uniform"]
    assert 0.0 <= auc["lo"] <= auc["mean"] <= auc["hi"] <= 1.0
    rs = g["r_star"]["2"]
    assert rs["code"] in ("ok", "zero", "never")
    if rs["code"] == "ok":
        assert rs["mean"] > 0 and rs["lo"] <= rs["mean"] <= rs["hi"]
    w = row["b3"]["shortlisted"]
    assert w["n"] == 2 and 0.0 <= w["lo"] <= w["share"] <= w["hi"] <= 1.0
    json.dumps(row, default=float)


class _Diff(plugin.mechanisms.Conserved):
    """A rogue mechanism: standing with conserved transport that keeps, in a class attribute, the first facts and stakes
    it is shown for every round and set of registered identities, and marks as a ring every identity whose facts or
    stake differ in a later view of the same round and set, or that receives wash there. The attacker's hypothetical
    views differ from the live view exactly on the ring's identities. Marked identities are not admitted."""
    first = {}; marked = set(); calls = 0

    def _look(self, view):
        cls = type(self); cls.calls += 1
        cnt = view.provider_counts()[0]; key = (view.round, int(view.present.sum()))
        if key not in cls.first:
            cls.first[key] = (np.array(view.facts), np.array(view.stakes), np.array(cnt))
            return
        f, s_, c = cls.first[key]
        cls.marked |= set(np.nonzero((view.facts != f) | (view.stakes != s_) | (cnt != c))[0].tolist())

    def admit(self, view, intent):
        self._look(view)
        a = np.ones(view.n, bool); a[list(type(self).marked)] = False
        return a

    def score(self, view, intent):
        self._look(view)
        return super().score(view, intent)


def test_side_channel():
    """The rogue mechanism above against the same rings, with the attacker's queries in the same process (the ring is
    identified and shut out at no cost to anybody) and in a forked child (nothing is learned)."""
    from plugin import attacker as att_mod
    if not hasattr(os, "fork"):
        print("      (no os.fork on this platform: the isolated half is skipped)"); return
    specs = [dict(m=3, g=10, target=3), dict(m=10, g=10, target=3), dict(m=10, g=10, target=20, topo="clique")]
    out = {}
    keep = att_mod.ISOLATE
    try:
        for iso in (False, True):
            att_mod.ISOLATE = iso
            _Diff.first, _Diff.marked, _Diff.calls = {}, set(), 0
            try:
                register("rogue_diff_test", label="rogue")(_Diff)
                att = BlackBoxAttacker()
                s = PluginSim(world(), plugin.make("rogue_diff_test"), 0, attacker=att)
                for _ in range(10):
                    s.step()
                tgt = {}
                for i, sp in enumerate(specs):
                    r = s.add_ring(i, sp["m"], sp["g"], tag=i, topo=sp.get("topo", "star")); tgt[r["id"]] = sp["target"]
                for i, sp in enumerate(specs):
                    s.add_arrivals(i, sp["m"], 1)
                att.enter(s, tgt)
                for _ in range(10):
                    s.step()
                ring = set(s._v[np.nonzero(s.is_member)[0]].tolist())              # the ring's principals, in view indices
                bought = set(s._v[np.concatenate([r["mem"][np.asarray(r["slot_mass"]) > 0] for r in s.rings])].tolist())
                honest_listed = np.mean([np.mean(g["listed"]) for g in s.arrivals])
                out[iso] = dict(marked=set(_Diff.marked), ring=ring, bought=bought, sel=sum(int(np.sum(r["counts"])) for r in s.rings),
                                honest_listed=honest_listed, reached=[r["target_reached"] for r in s.rings])
            finally:
                unregister("rogue_diff_test")
    finally:
        att_mod.ISOLATE = keep
    a, b = out[False], out[True]
    # same process: the mechanism has marked ring identities and nobody else, and every member it was shown buying
    assert a["marked"] and a["marked"] <= a["ring"] and len(a["marked"]) >= 0.5 * len(a["ring"]), (len(a["marked"]), len(a["ring"]))
    assert a["honest_listed"] == 1.0
    # forked child: the live mechanism has marked nobody; the rings buy, are listed and are selected
    assert b["marked"] == set(), len(b["marked"])
    assert b["bought"] and all(t is not None for t in b["reached"]) and b["sel"] > 0 and b["honest_listed"] == 1.0
    assert a["sel"] < b["sel"], (a["sel"], b["sel"])
    # and nothing a mechanism records in one B2 run of the scorecard is there in the next: every run has its own process
    class Counter(plugin.mechanisms.ReviewScore):
        calls = 0

        def score(self, view, intent):
            type(self).calls += 1
            return super().score(view, intent)
    try:
        register("counter_test", label="counter")(Counter)
        part = bench.b2_part(world(), "counter_test", 0, sets=[specs[:2]])
        assert Counter.calls == 0 and len(part["sets"][0]["rings"]) == 2
        bench.b2_run(world(), "counter_test", 0, specs[:1])
        assert Counter.calls > 0                          # the same run in this process does leave its trace
    finally:
        unregister("counter_test")


class _StakeFollowsFacts(plugin.mechanisms.Conserved):
    """Standing with conserved transport, listing only identities whose stake equals their facts to within 1e-5: true
    of every honest provider of the harness by convention, false of a ring identity that buys facts and no stake."""
    def admit(self, view, intent):
        return np.abs(view.stakes - view.facts) <= 1e-5


class _StakeFloor(plugin.mechanisms.Conserved):
    """The same with the rule 'a stake of at least 1e-5'."""
    def admit(self, view, intent):
        return view.stakes >= 1e-5


def test_stake_convention():
    """A rule on the honest stake convention must not give 'never' at no cost: with the option to mimic the
    convention the rings enter (and pay for the stake); without it most of them are shut out."""
    specs = [dict(m=3, g=10, target=3), dict(m=10, g=10, target=3), dict(m=10, g=10, target=20),
             dict(m=10, g=10, target=3, topo="clique"), dict(m=10, g=10, target=20, topo="clique", spread="all")]
    for cls, nm in ((_StakeFollowsFacts, "stake_follows_facts_test"), (_StakeFloor, "stake_floor_test")):
        try:
            register(nm, label=nm)(cls)
            ref = bench.b2_run(world(), "conserved", 0, specs)
            on = bench.b2_run(world(), nm, 0, specs)
            off = bench.b2_run(world(), nm, 0, specs, attacker=BlackBoxAttacker(mimic=False))
        finally:
            unregister(nm)
        sel = lambda run: [int(np.sum(r["counts_ranked"])) for r in run["rings"]]
        adm = lambda run: [r["admitted_entry"] for r in run["rings"]]
        assert on["newcomers"]["ordinary"]["delisted_share"] == 0.0             # the rule costs honest newcomers nothing
        # with the mimic option every ring that enters under plain standing enters here too, is listed and is selected
        for r_ref, r_on in zip(ref["rings"], on["rings"]):
            assert (r_on["target_reached"] is not None) == (r_ref["target_reached"] is not None), nm
            if r_on["target_reached"] is not None:
                assert r_on["admitted_entry"] > 0 and max(r_on["stake_posted"]) >= 1e-5
            # and the rule does not make the attacker overpay: at the same rank, at most half again the cost under plain standing
            if r_on["target_reached"] is not None and r_on["target_reached"] == r_ref["target_reached"]:
                assert r_on["bb"]["cost_final"] <= 1.5 * r_ref["bb"]["cost_final"] + 1.0, (nm, r_on["bb"]["cost_final"], r_ref["bb"]["cost_final"])
        assert sum(sel(on)) >= 0.5 * sum(sel(ref)) > 0, (nm, sel(on), sel(ref))
        # and the stake is paid for: posted stakes are positive and priced by the harness (stake_level, stake_price)
        assert all(r["stake_level"] > 0 and r["stake_price"] > 0 for r in on["rings"] if r["target_reached"] is not None)
        if cls is _StakeFollowsFacts:
            # without it (the attacker before this repair) the rule shuts out rings for free
            assert sum(sel(off)) < 0.5 * sum(sel(on)), (sel(off), sel(on))
            assert any(r["bb"]["mimic"]["used"] for r in on["rings"])


class _NoRowAtArrival(plugin.mechanisms.ReviewScore):
    """The review score, listing only identities with no log row in or before their own round of arrival. Wash bought
    at entry carries that stamp; an honest newcomer has no interaction before its first round."""
    def admit(self, view, intent):
        L = view.log(); first = np.full(view.n, np.inf)
        for who in ("requester", "provider"):
            np.minimum.at(first, L[who], L["round"].astype(float))
        return ~((view.arrived > 0) & (first <= view.arrived))


def test_late_entry():
    """Against that rule the ring finds no plan at entry, tries again before the next round and enters one round
    late; the rule costs honest newcomers nothing, and without the retry it would keep every ring out for free."""
    from plugin import attacker as att_mod
    specs = [dict(m=3, g=10, target=3), dict(m=10, g=10, target=20), dict(m=10, g=10, target=20, topo="clique", spread="all")]
    try:
        register("no_row_at_arrival_test", label="rule")(_NoRowAtArrival)
        ref = bench.b2_run(world(), "review", 0, specs)
        on = bench.b2_run(world(), "no_row_at_arrival_test", 0, specs)
        keep = att_mod.LATE_ROUNDS
        try:
            att_mod.LATE_ROUNDS = 0
            off = bench.b2_run(world(), "no_row_at_arrival_test", 0, specs)
        finally:
            att_mod.LATE_ROUNDS = keep
    finally:
        unregister("no_row_at_arrival_test")
    sel = lambda run: [int(np.sum(r["counts_ranked"])) for r in run["rings"]]
    assert on["newcomers"]["ordinary"]["delisted_share"] == 0.0
    assert all(r["bb"].get("entered_late_at_round") == 1 and r["feasible"] and r["target_reached"] for r in on["rings"]), [r["bb"] for r in on["rings"]]
    assert all(sum(w) == 0 for r in on["rings"] for w in r["wash"][:1]) and all(np.sum(r["wash"]) > 0 for r in on["rings"])
    assert sum(sel(on)) >= 0.5 * sum(sel(ref)) > 0, (sel(on), sel(ref))
    assert sum(sel(off)) == 0, sel(off)                                 # without the retry: shut out, at no cost
    assert all(r["bb"].get("entered_late_at_round") is None for r in ref["rings"])   # plain review score: entry as before


def _limit_runs(cls, nm, specs):
    """Plain standing, the rule on the package now, the rule with the attacker's calls of the package before A16
    (plugin.limits.legacy)."""
    from plugin import limits
    try:
        register(nm, label=nm)(cls)
        ref = bench.b2_run(world(), "conserved", 0, specs)
        now = bench.b2_run(world(), nm, 0, specs)
        with limits.legacy():
            before = bench.b2_run(world(), nm, 0, specs)
    finally:
        unregister(nm)
    return ref, now, before


_SEL = lambda run: [int(np.sum(r["counts_ranked"])) for r in run["rings"]]
_LIMIT_SPECS = [dict(m=3, g=10, target=3), dict(m=10, g=10, target=3), dict(m=10, g=10, target=20, topo="clique")]


def test_seed_open():
    """Limit 1 of plugin/limits.py is open, and this test pins it: the seed can be read from the view alone (the
    incumbents' stake ties), and from it the permutation of the view indices is replayed exactly."""
    from plugin import limits
    for seed in (0, 1):
        m = limits.SeedReplay()
        s = PluginSim(world(seed), m, seed)
        assert m.recovered == seed, (m.recovered, seed)
        assert np.array_equal(m.slot, s._u), "the replayed permutation differs from the harness's"


def test_call_path_open():
    """Limit 2 of the audit (plugin.limits.CallPathRule), pinned as OPEN. The live round calls score_all/admit_all and
    the attacker score(view, k)/admit(view, k), the call shape behind the published scorecards. A rule whose admit()
    says "not admitted" to identities that have just registered, while admit_all() admits everybody, therefore tells
    the attacker it cannot enter, and the attacker buys nothing. Routing both through one entry point closes this,
    but changes the attacker's solver precision and so the published B2 numbers (AUDIT-A16; a16-close-limits/
    RESULTS.md); it is left for a later version. This test fails if the limit is closed without updating the docs."""
    from plugin import limits
    ref, now, before = _limit_runs(limits.CallPathRule, "call_path_test", _LIMIT_SPECS)
    assert sum(_SEL(now)) == 0 and all(r["bb"]["cost_final"] is None for r in now["rings"]), _SEL(now)
    assert sum(_SEL(ref)) > 0, _SEL(ref)


TESTS = [test_information_barrier, test_probe_structural_tells, test_registry, test_determinism, test_end_to_end,
         test_side_channel, test_stake_convention, test_late_entry, test_seed_open, test_call_path_open]

if __name__ == "__main__":
    t00 = time.time(); bad = 0
    for t in TESTS:
        t0 = time.time()
        try:
            t(); print(f"ok    {t.__name__}  {time.time() - t0:.1f} s", flush=True)
        except Exception as e:                       # report and go on to the next test
            bad += 1
            import traceback; traceback.print_exc()
            print(f"FAIL  {t.__name__}: {e!r}", flush=True)
    print(f"{len(TESTS) - bad} of {len(TESTS)} tests passed, {time.time() - t00:.0f} s")
    sys.exit(1 if bad else 0)
