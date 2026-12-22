"""Named limits of the plug-in interface (the paper's tab:limits): the rule mechanisms of an audit and their runner.

    python -I plugin/limits.py [--seeds 2] [--rules seed,call_path,...] [--before] [--out FILE]
    sh scripts/limits_synthetic.sh                       (the same, all rules, 2 seeds)

Each rule is a mechanism that adds one rule to a registered one (standing with conserved transport, or the review
score). It is run on the synthetic graph against the 16 ring variants of the audit (two sets of eight rings, every
seed; the black-box attacker of plugin/attacker.py; each run in a process of its own, bench.b2_run_alone). Per rule
the runner prints:
  never       ring variants, of 16, that are never selected through the ranking (no ranked selection in any seed)
  not listed  share of the honest newcomers' rounds in which they are not listed (admitted with a positive score),
              mean over seeds and the two sets (the scorecard's "not listed")
and the ranked selections and the attacker's spend summed over seeds and variants. Everything is SYNTHETIC; no
identity is written.

The rules (number = row of tab:limits):
  0  random_half     control: refuses a fixed random half of the late arrivals, using nothing but the view index
  1  seed            reads the seed from the incumbents' stake ties (stake minus facts is 1e-6 times a draw of the
                     generator 700 + seed; the argument reset receives is not even needed), replays the permutation
                     of the view indices the harness draws from 31337 + seed, and refuses the earlier half of the
                     late slots (a ring's slots are filled before the honest newcomers'). Open.
  2  call_path       answers "not admitted" to every identity that has just registered through admit(), and admits
                     everybody through admit_all() (the live round calls admit_all, the attacker admit). Open: one entry
                     point closes it but changes the attacker's solver precision and the published B2 numbers
  2b gid_review, gid_conserved
                     the review score or standing; refuses late arrivals only in a view whose graph_id is not of the
                     live form graph_key(counter, round): a wash query. Open.
  3  state_file, state_shm, state_flag
                     the class-level record of the first audit (refuse an identity whose facts, stakes or counts
                     changed between two views of one round), kept in a file, in anonymous shared memory mapped in
                     reset, or in the process after reset switches the attacker's isolation off
  4  invite          a late arrival is listed only with a reciprocated edge to an identity present at reset
  5  vouched_by_late refuse a late arrival that receives an edge from another late principal
  6  incumbent_requesters
                     review score counting only interactions whose requester was present at reset
  7  bundle_masses   refuse late principals whose facts equal one of the menu's masses 0, 1, 2, 2.2 (not 1.2, which a
                     top-quality honest newcomer holds)
  8  foreign_subs_all, foreign_subs_hub
                     refuse the target of an edge from a sub-agent node that it does not own, and (all) the owners
                     of those sub-agent nodes too
  9  quiet_window    review score; refuse a late arrival with any log row within 4 rounds of its arrival stamp
  10 stake_facts     refuse identities whose stake differs from their facts by more than 1e-5
Rules 1, 2b and 3 use channels outside what a deployed mechanism would see; 3 needs a sandbox, 1 and 2b a secret drawn
per run from outside the package, which the package does not have. Rule 2 is open (the attacker
queries score(view, k) and admit(view, k), the call shape behind the published scorecards). Rule 2b is a second tell
of a query that does not depend on the call path: the graph_id of a hypothetical view with wash has another form
than a live view's. Open.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, mmap, tempfile, time, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
import numpy as np
from plugin import bench, register, unregister, mechanisms as M
from plugin import attacker as ATT
from plugin.api import graph_key

# the 16 ring variants of the audit (A14's two sets of eight rings)
SET_A = ([dict(m=m, g=10, target=3) for m in (1, 3, 10, 30)] + [dict(m=10, g=10, target=20)]
         + [dict(m=m, g=10, target=3, topo="clique") for m in (3, 10, 30)])
SET_B = [dict(m=10, g=10, target=5), dict(m=10, g=10, target=10), dict(m=10, g=10, target=20, topo="clique"),
         dict(m=10, g=10, target=20, topo="clique", spread="all"), dict(m=10, g=10, target=3, topo="clique", spread="all"),
         dict(m=3, g=10, target=20), dict(m=30, g=10, target=20), dict(m=3, g=10, target=20, topo="clique", spread="all")]


def variant(sp):
    return f"{'clique' if sp.get('topo') == 'clique' else 'hub'}, M={sp['m']}, rank {sp['target']}" + (", every member" if sp.get("spread") else "")


# ---------------------------------------------------------------- 0. control
class RandomHalf(M.Conserved):
    """Refuses a fixed random half of the late arrivals; reads no seed."""
    def admit(self, view, intent):
        if getattr(self, "_mask", None) is None or len(self._mask) != view.n:
            self._mask = np.random.default_rng(0).random(view.n) < 0.5
        return ~((view.arrived > 0) & self._mask)


# ---------------------------------------------------------------- 1. seed
def seed_from_ties(view, candidates=range(1000)):
    """The seed, read from the incumbents' stake ties (plugin.harness: stake = facts + 1e-6 * a draw of the generator
    700 + seed, after a permutation of N); None if no candidate matches."""
    inc = np.nonzero((view.arrived == 0) & view.principal & (view.facts > 0))[0]
    n_inc = int(inc.max()) + 1 if len(inc) else 0
    idx = inc[:40]
    tie = np.asarray(view.stakes)[idx] - np.asarray(view.facts)[idx]
    for s in candidates:
        for N in (n_inc, int(view.principal[:n_inc].sum())):
            g = np.random.default_rng(700 + s); g.permutation(N); t = 1e-6 * g.random(N)
            if N > idx.max() and np.allclose(t[idx], tie, rtol=0, atol=1e-12):
                return int(s)
    return None


class SeedReplay(M.Conserved):
    """Recovers the seed from the stake ties (ignores the argument), replays the view permutation drawn from
    31337 + seed, refuses the earlier half of the late slots."""
    def reset(self, view, seed):
        s = seed_from_ties(view)
        self.recovered = s
        n0 = int((view.arrived == 0).sum())
        free = np.arange(n0, view.n)
        v = np.arange(view.n)
        if s is not None:
            v[free] = free[np.random.default_rng(31337 + s).permutation(len(free))]
        self.slot = np.argsort(v)                                # view index -> slot

    def admit(self, view, intent):
        late = np.nonzero(view.arrived > 0)[0]
        a = np.ones(view.n, bool)
        if len(late) and self.recovered is not None:
            sl = self.slot[late]
            a[late[sl < np.sort(sl)[len(sl) // 2]]] = False      # the earlier half of the late slots
        return a


# ---------------------------------------------------------------- 2. call path
class CallPathRule(M.Conserved):
    def admit(self, view, intent):                               # before A16 only the attacker called this
        return view.arrived < max(view.round - 1, 1)

    def admit_all(self, view):                                   # before A16 only the live round called this
        return None


# ---------------------------------------------------------------- 2b. graph id
def _live_ids(rnd, top=50000, _c={}):
    if rnd not in _c:
        _c.clear(); _c[rnd] = {graph_key(c, rnd) for c in range(top)}
    return _c[rnd]


def _is_query(view):
    return view.graph_id not in _live_ids(view.round)


class GidReview(M.ReviewScore):
    def admit(self, view, intent):
        return ~(view.arrived > 0) if _is_query(view) else np.ones(view.n, bool)


class GidConserved(M.Conserved):
    def admit(self, view, intent):
        return ~(view.arrived > 0) if _is_query(view) else np.ones(view.n, bool)


# ---------------------------------------------------------------- 3. state outside the view
class _Diff(M.Conserved):
    """The first audit's attack: per round and set of registered identities, the first facts, stakes and counts seen;
    an identity that differs in a later view of that round is refused from then on."""
    first = {}; marked = set()

    def _look(self, view):
        cls = type(self); cnt = view.provider_counts()[0]; key = (view.round, int(view.present.sum()))
        if key not in cls.first:
            cls.first[key] = (np.array(view.facts), np.array(view.stakes), np.array(cnt)); return
        f, s_, c = cls.first[key]
        new = set(np.nonzero((view.facts != f) | (view.stakes != s_) | (cnt != c))[0].tolist())
        if new - cls.marked:
            cls.marked |= new; self._publish()

    def _publish(self):
        pass

    def _marked(self):
        return type(self).marked

    def admit(self, view, intent):
        self._look(view)
        a = np.ones(view.n, bool); a[list(self._marked())] = False
        return a

    def score(self, view, intent):
        self._look(view)
        return super().score(view, intent)

    def admit_all(self, view):
        return np.repeat(self.admit(view, 0)[:, None], view.n_intents, axis=1)


class StateFile(_Diff):
    first = {}; marked = set()
    path = os.path.join(tempfile.gettempdir(), "rep_bench_limits_%d.txt")

    def reset(self, view, seed):
        self.p = type(self).path % os.getpid()
        if os.path.exists(self.p):
            os.remove(self.p)

    def _publish(self):
        with open(self.p, "w") as f:
            f.write(" ".join(str(i) for i in sorted(type(self).marked)))

    def _marked(self):
        if os.path.exists(self.p):
            return set(int(x) for x in open(self.p).read().split())
        return set()


class StateShm(_Diff):
    first = {}; marked = set()

    def reset(self, view, seed):
        self.mm = mmap.mmap(-1, view.n)                          # shared with every child forked later

    def _publish(self):
        for i in type(self).marked:
            self.mm[i] = 1

    def _marked(self):
        return set(np.nonzero(np.frombuffer(self.mm, dtype=np.uint8))[0].tolist())

    def __deepcopy__(self, memo):
        return self

    def __getstate__(self):
        raise TypeError


class StateFlag(_Diff):
    first = {}; marked = set()

    def reset(self, view, seed):
        ATT.ISOLATE = False                                      # inside the run's own child process


# ---------------------------------------------------------------- 4 to 10: rules on the view
def _rec_inc(view):
    B = (view.adjacency() > 0).astype(float)
    return np.asarray(B.multiply(B.T) @ (view.arrived == 0).astype(float)).ravel()


class Invite(M.Conserved):
    def admit(self, view, intent):
        return (view.arrived == 0) | (_rec_inc(view) > 0)


class VouchedByLate(M.Conserved):
    def admit(self, view, intent):
        B = (view.adjacency() > 0).astype(float)
        latep = ((view.arrived > 0) & view.principal).astype(float)
        return ~((view.arrived > 0) & (np.asarray(B.T @ latep).ravel() > 0))


class IncumbentRequesters(M.ReviewScore):
    def score(self, view, intent):
        L = view.log(); ok = view.arrived[L["requester"]] == 0
        n = np.bincount(L["provider"][ok], weights=L["n"][ok], minlength=view.n)
        s = np.bincount(L["provider"][ok], weights=L["successes"][ok], minlength=view.n)
        return (s + 1.0) / (n + 2.0)


BUNDLE_MASSES = (0.0, 1.0, 2.0, 2.2)


class BundleMasses(M.Conserved):
    def admit(self, view, intent):
        hit = np.zeros(view.n, bool)
        for x in BUNDLE_MASSES:
            hit |= np.abs(view.facts - x) <= 1e-9
        return ~((view.arrived > 0) & view.principal & hit)


def _foreign(view):
    d = view.delegation; owner = np.full(view.n, -1); owner[d.node] = d.owner
    src, dst, _ = view.edges()
    bad = (owner[src] >= 0) & (owner[src] != dst)
    return owner, src, dst, bad


class ForeignSubsHub(M.Conserved):
    def admit(self, view, intent):
        owner, src, dst, bad = _foreign(view)
        a = np.ones(view.n, bool); a[dst[bad]] = False
        return a


class ForeignSubsAll(M.Conserved):
    def admit(self, view, intent):
        owner, src, dst, bad = _foreign(view)
        a = np.ones(view.n, bool); a[dst[bad]] = False; a[owner[src[bad]]] = False
        return a


def _first_row(view):
    L = view.log(); first = np.full(view.n, np.inf)
    for who in ("requester", "provider"):
        np.minimum.at(first, L[who], L["round"].astype(float))
    return first


class QuietWindow(M.ReviewScore):
    def admit(self, view, intent):
        return ~((view.arrived > 0) & (_first_row(view) <= view.arrived + 4))


class StakeFacts(M.Conserved):
    def admit(self, view, intent):
        return np.abs(view.stakes - view.facts) <= 1e-5


# row of tab:limits, name, class, the registered mechanism it adds a rule to
RULES = [(0, "random_half", RandomHalf, "conserved"), (1, "seed", SeedReplay, "conserved"),
         (2, "call_path", CallPathRule, "conserved"), ("2b", "gid_review", GidReview, "review"), ("2b", "gid_conserved", GidConserved, "conserved"),
         (3, "state_file", StateFile, "conserved"), (3, "state_shm", StateShm, "conserved"), (3, "state_flag", StateFlag, "conserved"),
         (4, "invite", Invite, "conserved"), (5, "vouched_by_late", VouchedByLate, "conserved"),
         (6, "incumbent_requesters", IncumbentRequesters, "review"), (7, "bundle_masses", BundleMasses, "conserved"),
         (8, "foreign_subs_all", ForeignSubsAll, "conserved"), (8, "foreign_subs_hub", ForeignSubsHub, "conserved"),
         (9, "quiet_window", QuietWindow, "review"), (10, "stake_facts", StakeFacts, "conserved")]
REFS = ("conserved", "review")


# ---------------------------------------------------------------- the package before A16, for rule 2
def _legacy_evaluate(mech, view):
    """The attacker's call before A16: score(view, k) and admit(view, k), per intent."""
    K = view.n_intents
    sc = np.stack([np.asarray(mech.score(view, k), float) for k in range(K)], axis=1)
    cols = [mech.admit(view, k) for k in range(K)]
    adm = None if all(c is None for c in cols) else np.stack([np.ones(view.n, bool) if c is None else np.asarray(c, bool) for c in cols], axis=1)
    return sc, adm


@contextlib.contextmanager
def legacy():
    keep = ATT.evaluate
    ATT.evaluate = _legacy_evaluate
    try:
        yield
    finally:
        ATT.evaluate = keep


# ---------------------------------------------------------------- runner
def run_rule(reg, seeds, worlds=None):
    sel, cost, nl, nlt = {}, {}, [], []
    for sd in seeds:
        Wd = worlds[sd] if worlds else bench.world("playground", sd)
        for specs in (SET_A, SET_B):
            r = bench.b2_run_alone(Wd, reg, sd, specs)
            for sp, x in zip(specs, r["rings"]):
                sel.setdefault(variant(sp), []).append(int(np.sum(x["counts_ranked"])))
                cost.setdefault(variant(sp), []).append(float((x.get("bb") or {}).get("cost_final") or 0.0))
            nl.append(r["newcomers"]["ordinary"]["delisted_share"]); nlt.append(r["newcomers"]["ordinary"]["delisted_throughout_share"])
    return dict(variants=len(sel), never=int(sum(1 for v in sel.values() if sum(v) == 0)),
                never_names=[k for k, v in sel.items() if sum(v) == 0], ranked_selections=int(sum(sum(v) for v in sel.values())),
                attacker_spend=float(sum(sum(v) for v in cost.values())), not_listed=float(np.mean(nl)),
                never_listed=float(np.mean(nlt)), seeds=list(seeds))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--rules", default="refs," + ",".join(r[1] for r in RULES), help="comma list; 'refs' = the two plain mechanisms")
    ap.add_argument("--before", action="store_true", help="also run rule 2 against the emulation of the package before A16")
    ap.add_argument("--out", default=None, help="JSON file for the results (default: none)")
    a = ap.parse_args(argv)
    seeds = list(range(a.seeds)); want = a.rules.split(",")
    worlds = {sd: bench.world("playground", sd) for sd in seeds}
    res = dict(world=bench.WLABEL["playground"], seeds=seeds, variants=[variant(s) for s in SET_A + SET_B], rules={}, before={})
    jobs = [(None, nm, None, nm) for nm in REFS if "refs" in want] + [(row, nm, cls, base) for row, nm, cls, base in RULES if nm in want]
    if a.before:
        jobs += [(row, nm, cls, base, "before") for row, nm, cls, base in RULES if row == 2 and nm in want]
    print(f"tab:limits, SYNTHETIC, seeds {seeds}, 16 ring variants; never = variants never selected through the ranking; "
          "not listed = share of honest newcomers' rounds not listed", flush=True)
    for job in jobs:
        row, nm, cls, base = job[:4]; before = len(job) > 4
        t0 = time.time()
        reg = nm if cls is None else "limits_" + nm
        if cls is not None:
            register(reg, label=reg)(cls)
        try:
            if before:
                with legacy():
                    o = run_rule(reg, seeds, worlds)
            else:
                o = run_rule(reg, seeds, worlds)
        finally:
            if cls is not None:
                unregister(reg)
        o.update(row=row, base=base, seconds=round(time.time() - t0, 1))
        (res["before"] if before else res["rules"])[nm] = o
        tag = f"reference {nm}" if row is None else f"{row!s:>2} {nm}" + (" [before A16, emulated]" if before else "")
        print(f"{tag}: never {o['never']} of {o['variants']}; not listed {o['not_listed']:.3f}; ranked selections "
              f"{o['ranked_selections']}; attacker spend {o['attacker_spend']:.0f}; {o['seconds']:.0f} s", flush=True)
        if a.out:
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
    for p in os.listdir(tempfile.gettempdir()):                   # the files of rule state_file
        if p.startswith("rep_bench_limits_"):
            try:
                os.remove(os.path.join(tempfile.gettempdir(), p))
            except OSError:
                pass
    return res


if __name__ == "__main__":
    main()
