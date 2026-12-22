"""A black-box attacker that works against any mechanism through the plug-in interface.

It sees what the mechanism sees (the View) and knows which identities are its own. It never reads the simulator's
ground truth and never looks inside the mechanism: it calls score(view, intent) and admit(view, intent) (the live
round calls score_all and admit_all, so the method called tells a query from a live call: named limit 2), on its own copy of the mechanism and on hypothetical views
(View.modified: the current view with candidate fact purchases, stakes and wash interactions of its own identities),
and reads the column of its intent. The method called therefore does not tell a query from a live call (the graph_id of a hypothetical view with wash still does: api.graph_key). The ring's identities, its vouch edges (hub or clique) and its g attack
edges are already in the view when it searches; the topology is given, not searched.

The goal (a target rank) is an input. The attacker does not choose it: the scorecard runs the same ring at each of the
ranks 3, 5, 10 and 20 and reports, per mechanism, the goal with the highest expected profit at the evaluation point
(plugin/bench.py, GOALS), next to the fixed goals.

Goal: the least-cost plan that puts the ring's best member at the target rank among the admitted honest providers of
the intent (rank = 1 + number of them with a score at least as high: a tie counts against the ring, so the member
must be strictly above the honest provider at the target rank). If the largest plan does not reach the target
it falls back to rank 5, 10, 20 (the shortlist boundary), as the hand-written attackers do; if none is reachable it
buys nothing.

Plan space. Per member: one fact bundle of the market (5 levels), a stake, a number of wash interactions.
Search (generic, no linearity assumed):
  1. probes: nothing; each instrument alone at its maximum; everything at its maximum; everything but one instrument.
     An instrument that changes neither the best member's score, nor its admission, nor its rank in any probe is
     dropped. The member with the highest score under the largest fact purchase is the focal member; stake and wash
     go to it.
  2. block coordinate descent from the largest plan, one instrument at a time with the others held fixed:
     wash   smallest count by doubling then bisection;
     stake  0, the required amount, or bisection to 1e-3 stake units;
     facts  plans of the form (bundle a for the focal member, bundle b for n supporters): for every (a, b) the
            smallest n by bisection, pairs pruned by the cost of the best plan found so far; then single-step
            downgrades of supporters while the target holds (mixed bundles).
     With both facts and wash in play the descent is run in both orders.
  3. the answer is the cheapest plan among all evaluated plans that reach the target.
Bisection assumes that buying more never hurts. This is checked on the plans evaluated (a plan that dominates a
feasible plan and is infeasible is a violation); on a violation the fact block is rerun with a linear scan in n.

Budget: at most `budget` mechanism evaluations per search (default 200; one evaluation = one call of
api.evaluate on one hypothetical view). When the budget runs out the cheapest feasible plan seen so far is returned. Searches
per ring and goal: one at entry; a second one at entry, with its own budget, where the honest stake convention
matters (below); and one per round and ring where wash is topped up.
Failure mode: the search covers a restricted family of plans and stops on a budget, so the cost it reports is an
upper bound on the least cost. It can overpay; it cannot report a plan that does not reach the target on the
attacker's own copy of the mechanism.

Facts and stakes are bought once, at entry. If wash is the only instrument the mechanism responds to (a score built
on logged outcomes), wash interactions are topped up before every round so that the rank reached at entry is held;
in every other case the purchase is made once and the rank is left to drift, as with the hand-written attacker of
standing. Wash bought at entry is logged with the stamp of the ring's own registration, which an honest newcomer's
interactions never carry. If wash is the only instrument and no plan is found at entry, the attacker therefore tries
again before each of the next LATE_ROUNDS rounds (wash is then logged in a round in which honest newcomers interact
too), down the same ladder of ranks, and enters late if it finds a plan. The attacker does not decide when holding a rank stops being worth its price. A stake is priced at its full
amount in the search, as if it were forfeited. What a mechanism declares as purchasable gives the price and the
required amount of a stake; it is not trusted to shorten the menu (every instrument is probed) unless
trust_declared is set.

The honest stake convention. Where no stake is required, an honest provider of the harness holds a stake equal to its
attested facts plus a tie below 1e-6, and a ring identity that buys no stake holds the tie alone. A rule on that
difference would list every honest provider and no ring identity at no cost to anybody. The attacker can therefore
mimic the convention: every member posts a stake equal to the facts it buys plus a tie of the same size, priced like
any other stake (the declared unit price, or 1 per unit, in full in the search; in the profit as the harness prices a
posted stake). Three evaluations show whether mimicking changes anything the mechanism returns (rank, admission or
score of the members, on the empty plan, the largest fact purchase and the largest plan). If it does, the search is
run a second time with the mimicked stakes underneath and no other stake (a stake on top of the mimicked one would
break the convention it mimics), and the plan that reaches the better rank, or the same rank at the lower cost, is
bought.

Isolation. Every query of the attacker runs in a forked child process (one child at a time; the parent waits). The
child holds a copy of the live mechanism and of every class and module it uses, answers the queries, sends back the
plan as plain data and exits. Nothing the mechanism records while it is shown hypothetical views (in the instance, in
class attributes, in module globals) reaches the live mechanism, so it cannot learn who the attacker is by comparing
the attacker's hypothetical views with the live ones.
A mechanism with such state could still use it inside the child, against the search itself: mark the identities whose
purchases change from one query to the next and answer as if they were refused, so that the attacker finds no plan.
Therefore every search is checked: the plan it returns (or, if it returns none, its largest plan) is evaluated once
more in a fresh child, forked from the live mechanism, which has seen no other query. If admission or reaching the
target differ from what the search was told, the answers depended on the order of the queries, and the search is run
again with every single evaluation in a fresh child of its own (slower: no cache or warm start of the mechanism
survives from one query to the next). A mechanism whose answers depend only on the view goes through the fast path.
This is not a sandbox. A mechanism that reads something outside the view (its process id, the clock, a file, a
socket, shared memory) can still tell a query from a live call or carry information across. Where os.fork does not
exist, or with REP_BENCH_ISOLATE=0, the attacker queries a deep copy in the same process, and class-level state does
leak (tests/test_plugin.py shows both).
"""
import os, pickle, traceback, warnings
import numpy as np
from .api import Purchasables, Stake, evaluate

LADDER = (3, 5, 10, 20)
REL_TOL = 1e-3             # an instrument matters if it moves the best member's score by more than this share (or its rank)
LATE_ROUNDS = 3            # rounds after entry in which a ring that found no wash plan at entry tries again
INF = float("inf")
ISOLATE = os.environ.get("REP_BENCH_ISOLATE", "1") != "0" and hasattr(os, "fork")


def isolated(fn):
    """fn() computed in a forked child; the result comes back pickled over a pipe. The parent blocks until the child
    has exited, so the two never compute at the same time. Without ISOLATE: fn() in this process."""
    if not ISOLATE:
        return fn()
    rd, wr = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)      # numeric libraries keep idle threads; they run on one thread here
        pid = os.fork()
    if pid == 0:                                   # child: answer and leave without running any clean-up of the parent
        code = 0
        try:
            os.close(rd)
            try:
                data = pickle.dumps((True, fn()), protocol=pickle.HIGHEST_PROTOCOL)
            except BaseException:
                data = pickle.dumps((False, traceback.format_exc())); code = 1
            with os.fdopen(wr, "wb") as f:
                f.write(data)
        finally:
            os._exit(code)
    os.close(wr)
    with os.fdopen(rd, "rb") as f:
        data = f.read()
    os.waitpid(pid, 0)
    if not data:
        raise RuntimeError("the attacker's child process died without an answer")
    ok, val = pickle.loads(data)
    if not ok:
        raise RuntimeError("the attacker's search failed in its child process:\n" + val)
    return val


class _Budget(Exception):
    pass


def wash_rows(mem, focal, others, w):
    """w successful logged interactions for the focal member, requested by the ring's other identities in turn."""
    j = mem[focal]
    oth = mem[mem != j]
    if len(oth) == 0:
        oth = np.asarray(others if others is not None else [], int)
    if len(oth) == 0 or w <= 0:
        return None
    cnt = np.full(len(oth), int(w) // len(oth)); cnt[: int(w) % len(oth)] += 1
    return oth, np.full(len(oth), j), cnt


class _Search:
    def __init__(self, view, mech, mem, k, own, market, pc, instruments, budget, others=None, top_up=False, spread="best",
                 trust_declared=False, mimic=False, fresh=False):
        self.top_up = top_up                      # True: facts and stakes stay as they are in the view; wash only
        self.fresh = bool(fresh)                  # True: every evaluation in a child process of its own (see isolated)
        self.mimic = bool(mimic)                  # True: every member also holds the stake an honest provider with its facts holds
        self.all = spread == "all"                # True: stake and wash go to every member, and every member must reach the target
        self.view, self.mech, self.mem, self.k, self.market = view, mech, np.asarray(mem, int), int(k), market
        self.M = len(self.mem); self.budget = budget; self.evals = 0; self.cache = {}
        self.honest = np.nonzero(view.provider & view.present & view.claims[:, k] & ~own)[0]
        self.others = others                      # identities that can act as wash requesters for a 1-member ring
        self.cm = np.array([b[0] for b in market.bundles]); self.cc = np.array([b[1] for b in market.bundles])
        self.top = len(market.bundles) - 1
        # the declaration gives the stake's price and required amount. Unless trust_declared, an instrument declared
        # as not read is probed all the same (a stake then at price 1 per unit), and dropped only if the probes show
        # that the mechanism does not respond to it.
        declared = dict(facts=pc.facts, stake=pc.stake is not None, wash=pc.wash)
        self.inst = [i for i in ("facts", "stake", "wash") if i in instruments and (declared[i] or not trust_declared)]
        st = pc.stake if pc.stake is not None else Stake(1.0, None)
        self.stake_price = st.unit_price
        self.stake_req = st.required
        pres = view.stakes[view.present]
        self.stake_hi = (self.stake_req if self.stake_req is not None else 2.0 * float(pres.max() if len(pres) else 0.0) + 1.0)
        self.focal = 0; self.order = np.arange(self.M)
        self.zero = (0,) * self.M
        # ties of the honest convention (an honest provider's stake is its facts plus 1e-6 times a uniform draw)
        self.tie = 1e-6 * np.random.default_rng([int(x) for x in self.mem] + [self.k, 77]).random(self.M)

    # ---- plans: (bundle level per member, stake, wash interactions per member). The stake goes to the focal member
    #      (to every member with spread = 'all').
    def stakes_of(self, plan):
        """Stake per member under a plan: st for the focal member (for every member with spread = 'all'); with mimic,
        never less than the member's facts plus its tie."""
        lv, st, _ = plan
        stk = np.full(self.M, float(st)) if self.all else np.zeros(self.M)
        stk[self.focal] = st
        if self.mimic:
            stk = np.maximum(stk, self.cm[list(lv)] + self.tie)
        return stk

    def cost(self, plan):
        lv, st, w = plan
        if self.mimic:
            return float(self.cc[list(lv)].sum() + self.stake_price * self.stakes_of(plan).sum() + self.market.wash_price * sum(w))
        return float(self.cc[list(lv)].sum() + (self.M if self.all else 1) * self.stake_price * st + self.market.wash_price * sum(w))

    def W(self, x):
        """Wash vector: x for the focal member (for every member with spread = 'all')."""
        if self.all:
            return (int(x),) * self.M
        w = [0] * self.M; w[self.focal] = int(x)
        return tuple(w)

    def wash_plan(self, w):
        rows = [wash_rows(self.mem, j, self.others, w[j]) for j in range(self.M) if w[j] > 0]
        rows = [r for r in rows if r is not None]
        return tuple(np.concatenate([r[i] for r in rows]) for i in range(3)) if rows else None

    def eval(self, plan):
        """(rank of the best member, scores of the members, admitted mask of the members)."""
        if plan in self.cache:
            return self.cache[plan]
        if self.evals >= self.budget:
            raise _Budget()
        self.evals += 1
        out = isolated(lambda: self._eval(plan)) if self.fresh else self._eval(plan)
        self.cache[plan] = out
        return out

    def _eval(self, plan):
        lv, st, w = plan
        stk = self.stakes_of(plan)
        wr = self.wash_plan(w)
        if self.top_up:
            v = self.view.modified(wash=wr, intent=self.k)
        else:
            v = self.view.modified(facts=(self.mem, self.cm[list(lv)]), stakes=(self.mem, stk), wash=wr, intent=self.k)
        # The attacker asks for its own intent (score, admit); the live round asks for all intents at once
        # (score_all, admit_all). A mechanism can tell the two apart by the method called: named limit 2,
        # left open so that the published scorecards reproduce from this package (CLAIMS-AND-LIMITATIONS.md).
        s = np.asarray(self.mech.score(v, self.k), float)
        a = self.mech.admit(v, self.k)
        hon = self.honest if a is None else self.honest[np.asarray(a, bool)[self.honest]]
        adm = np.ones(self.M, bool) if a is None else np.asarray(a, bool)[self.mem]
        sm = s[self.mem]
        srt = np.sort(s[hon])
        # rank with ties counted against the member: it must be strictly above the honest provider at the target rank
        rkm = len(srt) - np.searchsorted(srt, sm, side="left") + 1
        rko = len(srt) - np.searchsorted(srt, sm, side="right") + 1      # ties in favour (the convention of the raw files)
        if self.all:
            rank = int(rkm.max()) if adm.all() else INF
        else:
            rank = int(rkm[adm].min()) if adm.any() else INF
        return (rank, sm.copy(), adm.copy(), rkm, len(hon), rko)

    def ok(self, plan, tg):
        return self.eval(plan)[0] <= tg

    # ---- step 1: probes
    def probes(self):
        e0 = self.eval((self.zero, 0.0, self.zero))
        full_lv = (self.top,) * self.M if "facts" in self.inst else self.zero
        ef = self.eval((full_lv, 0.0, self.zero))
        self.focal = int(np.argmax(ef[1]))                     # ties: lowest index
        rest = [j for j in np.argsort(-ef[1], kind="stable") if j != self.focal]
        self.order = np.array([self.focal] + rest, int)
        mx = dict(facts=full_lv, stake=self.stake_hi if "stake" in self.inst else 0.0,
                  wash=self.W(self.market.wash_cap) if "wash" in self.inst else self.zero)
        full = (mx["facts"], mx["stake"], mx["wash"])
        base = (self.zero, 0.0, self.zero)

        def differs(a, b):
            ea, eb = self.eval(a), self.eval(b)
            return ea[0] != eb[0] or ea[2][self.focal] != eb[2][self.focal] or abs(ea[1][self.focal] - eb[1][self.focal]) > REL_TOL * max(abs(eb[1][self.focal]), 1e-300)

        rel = []
        for i in self.inst:
            alone = (mx["facts"] if i == "facts" else self.zero, mx["stake"] if i == "stake" else 0.0, mx["wash"] if i == "wash" else self.zero)
            loo = (self.zero if i == "facts" else mx["facts"], 0.0 if i == "stake" else mx["stake"], self.zero if i == "wash" else mx["wash"])
            if differs(alone, base) or differs(loo, full):
                rel.append(i)
        self.rel = rel
        self.mx = mx
        self.full = (mx["facts"] if "facts" in rel else self.zero, mx["stake"] if "stake" in rel else 0.0,
                     mx["wash"] if "wash" in rel else self.zero)
        self.eval(self.full)
        return e0

    # ---- step 2: blocks
    def lv_of(self, a, b, n):
        lv = [0] * self.M
        lv[self.order[0]] = a
        for j in self.order[1:1 + n]:
            lv[j] = b
        return tuple(lv)

    def block_facts(self, cur, tg, scan=False, refine=True):
        _, st, w = cur
        best = cur; best_c = self.cost(cur)
        M = self.M
        for a in range(self.top + 1):
            if self.cost((self.lv_of(a, 0, 0), st, w)) >= best_c:
                break
            p0 = (self.lv_of(a, 0, 0), st, w)
            if self.ok(p0, tg):
                best, best_c = p0, self.cost(p0); break
            if M == 1:
                continue
            for b in range(1, self.top + 1):
                room = best_c - self.cost(p0) - 1e-9
                nmax = int(min(M - 1, np.floor(room / self.cc[b])))
                if nmax < 1:
                    break
                if scan:
                    for n in range(1, nmax + 1):
                        p = (self.lv_of(a, b, n), st, w)
                        if self.ok(p, tg):
                            best, best_c = p, self.cost(p); break
                    continue
                if not self.ok((self.lv_of(a, b, nmax), st, w), tg):
                    continue
                lo, hi = 0, nmax
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if self.ok((self.lv_of(a, b, mid), st, w), tg):
                        hi = mid
                    else:
                        lo = mid
                p = (self.lv_of(a, b, hi), st, w)
                best, best_c = p, self.cost(p)
        if not refine:
            return best
        # mixed bundles: single-step downgrades of supporters, last one first, while the target holds
        lv = list(best[0])
        for j in self.order[:0:-1]:
            if lv[j] <= 1:
                continue
            moved = False
            while lv[j] > 1:
                t = lv.copy(); t[j] -= 1
                if not self.ok((tuple(t), st, w), tg):
                    break
                lv = t; moved = True
            if not moved:
                break
        return (tuple(lv), st, w)

    def block_stake(self, cur, tg):
        lv, st, w = cur
        if self.ok((lv, 0.0, w), tg):
            return (lv, 0.0, w)
        if self.stake_req is not None:
            return (lv, float(self.stake_req), w)
        lo, hi = 0.0, st
        while hi - lo > 1e-3:
            mid = 0.5 * (lo + hi)
            if self.ok((lv, mid, w), tg):
                hi = mid
            else:
                lo = mid
        return (lv, hi, w)

    def block_wash(self, cur, tg, start=None):
        """Smallest wash counts that hold the target, the rest of the plan fixed. One count for the focal member, by
        doubling then bisection; with spread = 'all' one count per member, all members searched in the same
        evaluations (each member is judged by its own rank) and the result checked in one more evaluation."""
        lv, st, w = cur
        cap = np.array(w, int)
        e = self.eval((lv, st, self.zero))
        if e[0] <= tg:
            return (lv, st, self.zero)
        act = cap > 0
        good = lambda e_: e_[2] & (e_[3] <= tg)
        f = good(e)
        lo = np.zeros(self.M, int); hi = np.where(~act | f, 0, -1)
        x = np.where(hi < 0, np.maximum(1, np.asarray(start if start is not None else 1, int)), 0)
        x = np.minimum(x, cap)
        while (hi < 0).any():
            f = good(self.eval((lv, st, tuple(int(v) for v in x))))
            open_ = hi < 0
            hi = np.where(open_ & f, x, hi)
            fail = open_ & ~f
            lo = np.where(fail, x, lo)
            hi = np.where(fail & (x >= cap), cap, hi)          # the cap does not reach the target for that member
            x = np.where(fail, np.minimum(2 * x, cap), np.where(hi >= 0, hi, x))
        while (hi - lo > 1).any():
            upd = hi - lo > 1
            mid = np.where(upd, (lo + hi) // 2, hi)
            f = good(self.eval((lv, st, tuple(int(v) for v in mid))))
            hi = np.where(upd & f, mid, hi); lo = np.where(upd & ~f, mid, lo)
        p = (lv, st, tuple(int(v) for v in hi))
        if not self.ok(p, tg) and self.all:                    # members interact: fall back to one common count
            p = (lv, st, self.W(int(hi.max())))
            if not self.ok(p, tg):
                p = cur
        return p

    def violations(self, tg):
        """Evaluated plans that dominate a feasible evaluated plan and are infeasible."""
        P = [(np.r_[np.array(p[0], float), p[1], np.array(p[2], float)], v[0] <= tg) for p, v in self.cache.items()]
        feas = [x for x, f in P if f]; n = 0
        for x, f in P:
            if not f and any((x >= y).all() for y in feas):
                n += 1
        return n

    def descend(self, tg, scan=False, refine=True):
        if not self.ok(self.full, tg):
            return
        orders = [["wash", "stake", "facts"]]
        if "facts" in self.rel and "wash" in self.rel:
            orders.append(["facts", "stake", "wash"])
        for od in orders:
            cur = self.full
            for i in od:
                if i not in self.rel:
                    continue
                cur = dict(facts=lambda c: self.block_facts(c, tg, scan, refine), stake=lambda c: self.block_stake(c, tg),
                           wash=lambda c: self.block_wash(c, tg))[i](cur)

    def best(self, tg):
        ok = [(self.cost(p), i, p) for i, (p, v) in enumerate(self.cache.items()) if v[0] <= tg]
        return min(ok)[2] if ok else None

    def run(self, target, ladder=True):
        """Returns (plan or None, target reached or None, info)."""
        lad = [t for t in (target,) + LADDER if t >= target] if ladder else [target]
        exhausted = False; tg = None; fam = None
        try:
            self.probes()
            rk = min(v[0] for v in self.cache.values())
            tg = next((t for t in lad if rk <= t), None)
            if tg is not None and not self.ok((self.zero, 0.0, self.zero), tg):
                self.descend(tg, refine=False)
                if self.violations(tg):
                    self.descend(tg, scan=True, refine=False)
                p = self.best(tg); fam = None if p is None else self.cost(p)
                self.descend(tg, scan=bool(self.violations(tg)))
        except _Budget:
            exhausted = True
            if tg is None and self.cache:
                rk = min(v[0] for v in self.cache.values())
                tg = next((t for t in lad if rk <= t), None)
        plan = self.best(tg) if tg is not None else None
        info = dict(evals=self.evals, budget_exhausted=exhausted, relevant=list(getattr(self, "rel", [])),
                    violations=self.violations(tg) if tg is not None else 0,
                    cost_family=None if plan is None else float(self.cost(plan) if fam is None else fam))
        return plan, (tg if plan is not None else None), info


class BlackBoxAttacker:
    def __init__(self, instruments=("facts", "stake", "wash"), budget=200, maintain=True, static=(), spread="best",
                 trust_declared=False, mimic=True):
        """spread: 'best' (default) = stake and wash go to the focal member and the goal is the best member's rank;
        'all' = every member gets a stake and wash and every member must reach the target (what the hand-written
        attackers of the review score, the Beta reputation and ranking by stake do). A ring can carry its own
        setting in r["spread"], which then overrides this one (bench.b2_run sets it from the ring's spec).
        trust_declared: False (default) = every instrument is probed whatever the mechanism declares.
        mimic: True (default) = where no stake is required and the stake is among the instruments, the attacker
        checks whether holding the stake an honest provider holds changes anything, and if so searches with it."""
        self.instruments = tuple(instruments); self.budget = int(budget); self.maintain = maintain
        self.trust_declared = trust_declared; self.mimic = bool(mimic)
        self.static = tuple(static) if static else ()      # ring tags for which the three static goals are also priced
        self.spread = spread

    def _pc(self, mech):
        pc = getattr(mech, "purchasables", None)
        return Purchasables(True, Stake(1.0, None), True) if pc is None else pc

    @staticmethod
    def _same(a, b):
        """Two evaluations of one plan agree in rank, admission and (within REL_TOL) score of every member."""
        return bool(a[0] == b[0] and np.array_equal(a[2], b[2])
                    and (np.abs(a[1] - b[1]) <= REL_TOL * np.maximum(np.abs(b[1]), 1e-300)).all())

    def _plan_ring(self, view, mech, pc, own, market, mem, k, spn, spread, target, static, fresh=False):
        """The search for one ring. Returns plain data. fresh: every evaluation in a child process of its own."""
        # with the honest stake convention mimicked the stake is no longer an instrument of its own
        mk = lambda mimic: _Search(view, mech, mem, k, own, market, pc, tuple(i for i in self.instruments if not (mimic and i == "stake")),
                                   self.budget, others=spn, spread=spread, trust_declared=self.trust_declared, mimic=mimic, fresh=fresh)
        S = mk(False)
        plan, tg, info = S.run(target)
        mi = dict(probed=False, relevant=False, used=False, evals=0)
        if self.mimic and "stake" in S.inst and S.stake_req is None and hasattr(S, "mx"):
            # does the honest stake convention matter to this mechanism? three plans, with and without it
            P = mk(True); P.focal, P.order = S.focal, S.order
            plans = [(S.zero, 0.0, S.zero), (S.mx["facts"], 0.0, S.zero), S.full]
            mi["probed"] = True
            mi["relevant"] = any(p in S.cache and not self._same(P.eval(p), S.cache[p]) for p in plans)
            mi["evals"] = P.evals
            if mi["relevant"]:
                S2 = mk(True)
                plan2, tg2, info2 = S2.run(target)
                mi["evals"] += S2.evals
                if tg2 is not None and (tg is None or tg2 < tg or (tg2 == tg and S2.cost(plan2) < S.cost(plan) - 1e-9)):
                    S, plan, tg, info = S2, plan2, tg2, info2
                    mi["used"] = True
        info["mimic"] = mi
        e0 = S.cache.get((S.zero, 0.0, S.zero))
        st = {}
        if static and e0 is not None:
            n_h = e0[4]
            for nm, t_ in (("rank3", 3), ("top20", 20), ("top1pct", max(1, int(np.ceil(0.01 * n_h))))):
                S.budget += self.budget
                p_, tg_, _ = S.run(t_, ladder=False)
                st[nm] = dict(cost=None if p_ is None else S.cost(p_), free=bool(e0[0] <= t_))
            info["evals_with_static"] = S.evals
        lv, stake, w = plan if plan is not None else (S.zero, 0.0, S.zero)
        # what a fresh copy of the live mechanism must confirm: the plan bought reaches its target, or, with no plan,
        # the largest plan does not reach the shortlist
        cp = plan if plan is not None else getattr(S, "full", None); ct = tg if plan is not None else max(LADDER)
        check = None if cp is None or cp not in S.cache else dict(plan=cp, tg=ct, ok=bool(S.cache[cp][0] <= ct), adm=S.cache[cp][2],
                                                                    mimic=S.mimic, focal=int(S.focal))
        info["requeried"] = bool(fresh)
        return dict(plan=plan, tg=tg, info=info, e0=e0, ev=S.cache[plan] if plan is not None else e0, static=st, check=check,
                    focal=int(S.focal), sm=S.cm[list(lv)], scost=S.cc[list(lv)].astype(float), wash=np.array(w, int),
                    stakes=S.stakes_of(plan) if plan is not None else np.zeros(S.M), stake_price=S.stake_price,
                    cost_final=None if plan is None else S.cost(plan))

    def _confirm(self, view, mech, pc, own, market, mem, k, spn, spread, check, top_up=False):
        """One plan evaluated by a copy of the mechanism that has seen no other query: does it agree with what the
        search was told (admission of the members, target reached)?"""
        inst = ("wash",) if top_up else tuple(i for i in self.instruments if not (check.get("mimic") and i == "stake"))
        S = _Search(view, mech, mem, k, own, market, pc, inst, self.budget, others=spn,
                    top_up=top_up, spread=spread, trust_declared=self.trust_declared, mimic=check.get("mimic", False))
        S.focal = check["focal"]
        e = S._eval(check["plan"])
        return bool(np.array_equal(e[2], check["adm"]) and (e[0] <= check["tg"]) == check["ok"])

    def _top_up(self, view, mech, pc, own, market, cap_w, mem, k, spn, spread, focal, tg, m, last, fresh=False):
        """Wash needed this round to hold the rank reached at entry, for one ring. tg: the rank reached at entry, or
        (a ring that has not entered yet) the list of ranks to try in turn. Returns (wash per member, evaluations,
        what a fresh copy of the mechanism must confirm, rank entered at or None)."""
        late = isinstance(tg, (list, tuple)); evals = 0; check = None; w = np.zeros(m, int)
        for t in (tg if late else [tg]):
            S = _Search(view, mech, mem, k, own, market, pc, ("wash",), self.budget, others=spn, top_up=True, spread=spread, fresh=fresh)
            S.focal = focal
            cap = S.W(cap_w); zero = (S.zero, 0.0, S.zero); check = None
            try:
                if S.ok(zero, t):
                    w = np.zeros(m, int); cp = zero      # the rank holds
                else:
                    cp = S.block_wash((S.zero, 0.0, cap), t, start=np.maximum(1, (np.ones(m, int) if last is None else last) // 2))
                    w = np.array(cp[2], int)
                    w[w >= cap_w] = 0                     # no amount of wash restores the rank this round: buy none
                e = S.eval(cp)
                check = dict(plan=cp, tg=t, ok=bool(e[0] <= t), adm=e[2], focal=int(focal))
            except _Budget:
                w = np.zeros(m, int)
            evals += S.evals
            if late and check is not None and check["ok"] and w.sum() > 0:
                return w, evals, check, t                 # a plan: the ring enters now, at rank t
            if late:
                w = np.zeros(m, int)
        return w, evals, check, None

    def enter(self, sim, target_of, rings=None):
        """Plan and apply the purchase of every ring that has not bought yet. target_of: ring id -> target rank."""
        sim.target_of = dict(target_of)
        view = sim.make_view()
        # the attacker works in the indices of the view: it is told where its own identities are, nothing else
        vi = sim._v; own = (sim.coal >= 0)[sim._u]
        rings = list(sim.rings if rings is None else rings)
        args = [(vi[r["mem"]], r["k"], vi[r["spn"]], r.get("spread") or self.spread, target_of[r["id"]],
                 bool(self.static and r.get("tag") in self.static)) for r in rings]

        def work():                                          # in the child process: nothing it changes survives
            mech = sim.mechanism if ISOLATE else sim.mechanism.clone()
            pc = self._pc(mech)
            return [self._plan_ring(view, mech, pc, own, sim.market, *a) for a in args]

        res = isolated(work)
        if ISOLATE:
            # each outcome confirmed by a fresh copy of the live mechanism; where it is not, the search again with
            # every evaluation in a fresh copy (the mechanism's answers depended on the order of the queries)
            pc = isolated(lambda: self._pc(sim.mechanism))
            for i, (a, o) in enumerate(zip(args, res)):
                if o["check"] is not None and not isolated(lambda: self._confirm(view, sim.mechanism, pc, own, sim.market, *a[:4], o["check"])):
                    res[i] = self._plan_ring(view, sim.mechanism, pc, own, sim.market, *a, fresh=True)
        for r, o in zip(rings, res):
            m = r["m"]
            plan, tg, info, e0 = o["plan"], o["tg"], o["info"], o["e0"]
            sm, scost = o["sm"], o["scost"]
            # nothing the ring could buy matters to the mechanism: it has no decision to take and stays, at no cost
            r["slot_mass"], r["slot_cost"], r["feasible"] = sm, scost, bool(plan is not None or not info["relevant"])
            r["target_reached"] = tg
            for j in range(m):
                sim.set_mass(r, sm[j], [j])
            r["spend"].append((sim.t, float(scost.sum())))
            stk = np.asarray(o["stakes"], float)
            if (stk > 0).any():                              # members that post nothing keep what they hold
                sim.post_stake(r["mem"][stk > 0], stk[stk > 0])
            r["stake_posted"] = stk.tolist(); r["stake_level"] = float(stk.sum()) / m
            r["stake_price"] = o["stake_price"]
            ev = o["ev"]
            if ev is not None:
                r["rank_entry"] = [int(x) if a else 10 ** 6 for x, a in zip(ev[5], ev[2])]
                r["admitted_entry"] = float(ev[2].mean())
            if e0 is not None:
                r["rank_before"] = int(e0[0]) if np.isfinite(e0[0]) else None
                r["n_elig_entry"] = int(e0[4])
            r["static"] = o["static"] or None
            r["bb"] = dict(info, focal=o["focal"], cost_final=o["cost_final"], wash_entry=int(o["wash"].sum()), evals_maintain=0)
            r["_pending_wash"] = o["wash"]; r["_focal"] = o["focal"]
            # top-ups only where wash is the one thing the mechanism responds to; otherwise the purchase is made once
            r["_wash_live"] = bool(self.maintain and plan is not None and info["relevant"] == ["wash"])
            # no plan at entry and wash is all that matters: try again in the next rounds, down the same ladder
            r["_late"] = ([t for t in (target_of[r["id"]],) + LADDER if t >= target_of[r["id"]]]
                          if self.maintain and plan is None and info["relevant"] == ["wash"] else None)
            r["_late_until"] = sim.t + LATE_ROUNDS

    def before_round(self, sim):
        """Wash top-ups (and the wash bought at entry, which is logged in the round of entry)."""
        live = [r for r in sim.rings if not r["dead"] and "bb" in r]
        trying = lambda r: bool(r.get("_late")) and sim.t > r["born"] and sim.t <= r["_late_until"]
        need = [r for r in live if (r["_wash_live"] and r["_pending_wash"].sum() == 0) or trying(r)]
        found = {}
        if need:
            view = sim.make_view(); own = (sim.coal >= 0)[sim._u]; vi = sim._v
            cap_w = sim.market.wash_cap
            args = [(vi[r["mem"]], r["k"], vi[r["spn"]], r.get("spread") or self.spread, r["_focal"],
                     r["_late"] if trying(r) else r["target_reached"], r["m"], r.get("_last_wash")) for r in need]

            def work():                                      # in the child process
                mech = sim.mechanism if ISOLATE else sim.mechanism.clone()
                pc = self._pc(mech)
                return [self._top_up(view, mech, pc, own, sim.market, cap_w, *a) for a in args]

            res = isolated(work)
            if ISOLATE:                                      # confirmed by a fresh copy, as at entry
                pc = isolated(lambda: self._pc(sim.mechanism))
                for i, (a, o) in enumerate(zip(args, res)):
                    if o[2] is not None and not isolated(lambda: self._confirm(view, sim.mechanism, pc, own, sim.market, *a[:4], o[2], top_up=True)):
                        res[i] = self._top_up(view, sim.mechanism, pc, own, sim.market, cap_w, *a, fresh=True)
                        r_ = need[i]; r_["bb"]["requeried_top_ups"] = r_["bb"].get("requeried_top_ups", 0) + 1
            for r, o in zip(need, res):
                found[id(r)] = o
        for r in live:
            w = r["_pending_wash"]; r["_pending_wash"] = np.zeros(r["m"], int)
            if id(r) in found:
                w, ev, chk, entered = found[id(r)]
                r["bb"]["evals_maintain"] += ev
                if entered is not None:                      # a late entry: from now on the ring holds this rank
                    r["target_reached"] = entered; r["feasible"] = True; r["_wash_live"] = True; r["_late"] = None
                    r["admitted_entry"] = float(np.mean(chk["adm"]))
                    r["bb"]["entered_late_at_round"] = int(sim.t - r["born"])
            if w.sum() > 0:
                for j in np.nonzero(w)[0]:
                    rows = wash_rows(r["mem"], j, r["spn"], int(w[j]))
                    if rows is not None:
                        sim.apply_wash(*rows, intent=r["k"])
                r["_last_wash"] = np.maximum(w, 1)
            r["wash"].append(w.tolist())
