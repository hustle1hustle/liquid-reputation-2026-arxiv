"""A5r re-entry under nullifier-bound identities: dynamic simulation.

Forest world = SIMULATION SEEDED BY REAL DATA. Extends the A2 attack-profit simulation
(attack_profit/sim_profit.py, imported, not edited) and the harness in core.
Never prints or writes a user id: nodes are integer indices, outputs are per-round counts.

Ring: the A2 hub ring, m = 10 identities, g = 10 attack edges, conserved transport, least-cost
purchase to rank 3 at round 10. Detection with probability p per fraudulent interaction, revocation
tau rounds after the round of detection, re-entry inside the loop.

Ring kinds
  free_ring  A2 baseline, ring-wide revocation, fresh identities are free (run V2, scope ring).
  null       every identity belongs to one person, one identity per person per context (intent).
             A marked person holds no identity in that context again. Nothing is burned: the
             person's facts are untouched, they simply cannot be presented in that context.
             rule 'a': only the detected person is marked.
             rule 'b': the detected person and every live ring member that holds purchased facts
                       (the funding members) are marked.
             P = persons the attacker controls in total (None = unlimited). While spare persons
             remain, a new person takes each vacated slot and buys that slot's bundle (it arrives
             with no facts). With P = None and rule 'a' this is exactly A2's member-only
             re-entry with free fresh identities; the price of a person is applied in analysis.
             When no spare person remains the ring reorganises: the live member with the least
             purchased mass becomes the hub (hub rotation), and live members without facts buy
             the funding bundle up to the plan's number of funders.
             clean = True: non-hub members do not serve (they cannot be selected or detected).
             replan = True: after every reorganisation the ring recomputes the least-cost purchase
             that puts the hub back at its target rank, buying larger bundles for the persons it
             still has (group 4; the main runs keep the entry plan fixed, as A2 does).

Usage: NPROC=4 A5_SEEDS=20 python -B sim_reentry.py        (resumable: finished tasks are skipped)
"""
import os, sys, json, time, copy
HERE = os.path.dirname(os.path.abspath(__file__))
A2 = os.path.normpath(os.path.join(HERE, "..", "attack_profit"))
ABM = os.path.normpath(os.path.join(HERE, "..", "core"))
sys.path.insert(0, ABM); sys.path.insert(0, A2)
import numpy as np
from common import ALPHA, K, load, ppr
from worlds import forest_world
from sim_profit import MSim, BUNDLES, T0, MULT

OUT = os.path.join(HERE, "out")
M, G, TARGET = 10, 10, 3
N_ATT = 12000
COST_OF = {round(m_, 3): c_ for m_, c_ in BUNDLES}
THETAS = [0.001, 0.01, 0.05, 0.1]
MAX_COLL = 3
P_GRID = [0.05, 0.1, 0.5]
TAU_GRID = [0, 2, 10]


class NSim(MSim):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        N, S = self.N, self.S
        par = np.asarray(self.s_src[1], int)                # parent agent of each honest sub-agent
        own = par.copy()
        for _ in range(10):
            hi = own >= N
            if not hi.any():
                break
            own[hi] = par[own[hi] - N]
        self.sub_owner = own
        self.evlog = {}

    def log(self, r, **kw):
        self.evlog.setdefault(r["tag"], []).append(dict(t=int(self.t), **kw))

    # ---------------- rings ----------------
    def add_null(self, k, tag, p_det, tau, rule, P, clean=False, replan=False):
        r = self.add_ring(k, M, G, tag, p_det=p_det, tau=tau, scope="member", reenter=True, topo="star")
        r.update(null=True, rule=rule, P=P, spare=None if P is None else P - M, clean=clean, replan=replan, n_coll=0, coll=[],
                 n_replan=0, replan_spend=0.0)
        r["hon"] = set(int(v) for v in self.s_src[-1][-G:])
        if clean:
            self.provider[r["mem"][1:]] = False
        return r

    def post_buy(self):
        for r in self.rings:
            if r.get("null"):
                sm = np.asarray(r["slot_mass"], float)
                r["cur_mass"] = sm.copy()
                r["plan_n"] = int((sm[1:] > 0).sum())
                r["plan_bs"] = float(sm[1:].max()) if r["plan_n"] else 0.0

    def _new_person(self, r, j):
        self._replace_slot(r, j)
        r["cur_mass"][j] = r["slot_mass"][j]
        if r["gslot"][j] > 0:
            r["hon"].update(int(v) for v in self.s_src[-1][-int(r["gslot"][j]):])
        if r["clean"] and j != 0:
            self.provider[r["mem"][j]] = False
        if r["spare"] is not None:
            r["spare"] -= 1

    def _promote(self, r, i):
        """Hub rotation: the person in slot i becomes the hub. Its pending revocation, if any, moves with it."""
        a, b = r["mem"][i], r["spn"][i]
        r["mem"][0], r["spn"][0] = a, b
        r["alive"][0] = True; r["alive"][i] = False
        r["cur_mass"][0] = r["cur_mass"][i]; r["cur_mass"][i] = 0.0
        r["rev_at"][0] = r["rev_at"][i]; r["rev_at"][i] = -1
        self.provider[a] = True
        live = r["alive"] & (np.arange(r["m"]) != 0)
        others = r["mem"][live]; sp_ = np.r_[r["spn"][live], b]
        src = [np.full(len(others), a), others, sp_]; dst = [others, np.full(len(others), a), np.full(len(sp_), a)]
        self._edges(np.concatenate([np.asarray(x, int) for x in src]), np.concatenate([np.asarray(x, int) for x in dst]))
        want = float(r["slot_mass"][0])
        if r["cur_mass"][0] < want - 1e-9:                  # top up to the plan's hub bundle
            cost = COST_OF[round(want, 3)] - COST_OF[round(float(r["cur_mass"][0]), 3)]
            self.set_mass(r, want, [0]); r["cur_mass"][0] = want
            r["spend"].append((self.t, float(max(cost, 0.0))))

    def _topup(self, r):
        if r["plan_n"] == 0:
            return
        idx = np.nonzero(r["alive"])[0]; idx = idx[idx != 0]
        need = r["plan_n"] - int((r["cur_mass"][idx] > 0).sum())
        for j in idx:
            if need <= 0:
                break
            if r["cur_mass"][j] <= 0:
                self.set_mass(r, r["plan_bs"], [j]); r["cur_mass"][j] = r["plan_bs"]
                r["spend"].append((self.t, float(COST_OF[round(r["plan_bs"], 3)]))); need -= 1

    def _replan(self, r):
        """Least-cost upgrade of the bundles of the persons still in the ring that puts the hub back at its
        target rank (then 5, 10, 20), by linear response of the fixed point. Nothing is bought if the
        shortlist is out of reach."""
        if not r["alive"][0]:
            return
        k = r["k"]; hub = int(r["mem"][0]); W = self.matrix()
        live = np.nonzero(r["alive"])[0]; spk = live[live != 0]
        r0 = ppr(W, self.mass * self.active * self.claims[:, k], tol=1e-6, maxit=150)
        v = np.sort(r0[self.honest_elig(k)])[::-1]
        Qa = np.zeros(self.T); Qa[hub] = 1.0; Qa[r["spn"][0]] = MULT - 1
        u_h = float(ppr(W, Qa, tol=1e-6, maxit=150)[hub]); u_s = 0.0
        if len(spk):
            Qb = np.zeros(self.T); Qb[r["mem"][spk]] = 1.0; Qb[r["spn"][spk]] = MULT - 1
            u_s = float(ppr(W, Qb, tol=1e-6, maxit=150)[hub]) / len(spk)
        base = float(r0[hub]); ch = float(r["cur_mass"][0]); cost_of = lambda m_: COST_OF[round(float(m_), 3)]
        tg0 = r.get("target_reached") or TARGET
        for tg in [t_ for t_ in (tg0, 5, 10, 20) if t_ >= tg0]:
            thr = float(v[min(tg, len(v)) - 1]) * (1 + 1e-9)
            if base >= thr:
                return
            best = None
            for bh_m, bh_c in BUNDLES:
                if bh_m < ch - 1e-9:
                    continue
                c_h = bh_c - cost_of(ch); rest = thr - base - (bh_m - ch) * u_h
                if rest <= 0:
                    cand = (c_h, bh_m, None, [])
                    best = cand if best is None or cand[0] < best[0] else best
                    continue
                for bs_m, bs_c in BUNDLES[1:]:
                    ups = sorted(((bs_c - cost_of(r["cur_mass"][j])) / max((bs_m - r["cur_mass"][j]) * u_s, 1e-300), int(j))
                                 for j in spk if r["cur_mass"][j] < bs_m - 1e-9)
                    got = 0.0; cst = c_h; pick = []
                    for _, j in ups:
                        if got >= rest:
                            break
                        got += (bs_m - r["cur_mass"][j]) * u_s; cst += bs_c - cost_of(r["cur_mass"][j]); pick.append(j)
                    if got >= rest:
                        cand = (cst, bh_m, bs_m, pick)
                        best = cand if best is None or cand[0] < best[0] else best
            if best is not None:
                cst, bh_m, bs_m, pick = best
                if bh_m > ch + 1e-9:
                    self.set_mass(r, bh_m, [0]); r["cur_mass"][0] = bh_m
                for j in pick:
                    self.set_mass(r, bs_m, [j]); r["cur_mass"][j] = bs_m
                if cst > 0:
                    r["spend"].append((self.t, float(cst))); r["n_replan"] += 1; r["replan_spend"] += float(cst)
                return

    def collateral(self, r):
        """Who would a graph-computed rule (b) mark? Share of the detected hub's standing in its context
        contributed by each person's facts (own node plus sub-agents), by a reverse walk from the hub."""
        W = self.matrix(); k = r["k"]; d = int(r["mem"][0]); N, S = self.N, self.S
        rs = np.asarray(W.sum(1)).ravel(); inv = np.where(rs > 0, 1 / np.maximum(rs, 1e-300), 0.0)
        e = np.zeros(self.T); e[d] = 1.0; y = e.copy()
        for _ in range(200):
            yn = e + ALPHA * inv * (W @ y)
            if np.abs(yn - y).max() < 1e-10:
                y = yn; break
            y = yn
        c = self.mass * self.active * self.claims[:, k] * y
        tot = max(c.sum(), 1e-300)
        hon = c[:N] + np.bincount(self.sub_owner, weights=c[N:N + S], minlength=N)
        hon = hon / tot
        live = np.nonzero(r["alive"])[0]
        ring = (c[r["mem"][live]] + c[r["spn"][live]]) / tot
        fund = ring[(live != 0) & (r["cur_mass"][live] > 0)]
        ae = np.zeros(N, bool); ae[list(r["hon"])] = True
        o = dict(t=int(self.t), hub_share=float(ring[live == 0].sum()), ring_share=float(ring.sum()),
                 honest_share=float(hon.sum()), n_funders=int(len(fund)),
                 funder_share_min=float(fund.min()) if len(fund) else None,
                 funder_share_median=float(np.median(fund)) if len(fund) else None,
                 n_honest_positive=int((hon > 0).sum()), n_attack_edge_holders=int(ae.sum()),
                 attack_edge_share=float(hon[ae].sum()),
                 honest_ge={str(th): int((hon >= th).sum()) for th in THETAS},
                 attack_edge_ge={str(th): int((hon[ae] >= th).sum()) for th in THETAS},
                 funders_ge={str(th): int((fund >= th).sum()) for th in THETAS})
        if len(fund):
            o["honest_ge_min_funder"] = int((hon >= fund.min()).sum())
            o["honest_ge_median_funder"] = int((hon >= np.median(fund)).sum())
            o["attack_edge_ge_min_funder"] = int((hon[ae] >= fund.min()).sum())
        r["coll"].append(o)

    def _revocations(self):
        t = self.t
        for r in list(self.rings):
            if r["dead"] or r["p_det"] <= 0:
                continue
            if not r.get("null"):                            # A2 ring-wide revocation with free re-entry
                if r["ring_rev_at"] >= 0 and t >= r["ring_rev_at"]:
                    self.active[r["mem"]] = False; self.active[r["spn"]] = False
                    r["alive"][:] = False; r["dead"] = True; r["n_rev"] += 1
                    n = self.add_ring(r["k"], r["m"], r["g"], r["tag"], r["p_det"], r["tau"], "ring", True, r["topo"])
                    n["root"] = r.get("root", r["id"]); n["slot_mass"], n["slot_cost"] = r["slot_mass"], r["slot_cost"]
                    for j in range(n["m"]):
                        self.set_mass(n, n["slot_mass"][j], [j])
                    n["spend"].append((t, float(np.sum(n["slot_cost"]))))
                    self.log(r, marks=int(r["m"]), hub=1, new=0, reentry=1, unfilled=0, dead=0)
                continue
            due = np.nonzero((r["rev_at"] >= 0) & (t >= r["rev_at"]) & r["alive"])[0]
            if len(due) == 0:
                continue
            mark = set(int(j) for j in due)
            if r["rule"] == "b":
                if r["n_coll"] < MAX_COLL and r["alive"][0]:
                    self.collateral(r); r["n_coll"] += 1
                mark |= set(int(j) for j in np.nonzero(r["alive"] & (r["cur_mass"] > 0))[0])
            hub_hit = int(0 in mark)
            for j in mark:
                self.active[r["mem"][j]] = False; self.active[r["spn"][j]] = False
                r["alive"][j] = False; r["rev_at"][j] = -1; r["cur_mass"][j] = 0.0
            r["n_rev"] += len(mark)
            vac = sorted([j for j in range(r["m"]) if not r["alive"][j]], key=lambda j: (j != 0, -r["slot_mass"][j], j))
            new = 0
            for j in vac:
                if r["spare"] is None or r["spare"] > 0:
                    self._new_person(r, j); new += 1
            unfilled = int(not r["alive"].all())
            reentry = 0; dead = 0
            if not r["alive"].any():
                r["dead"] = True; dead = 1
            else:
                if not r["alive"][0]:
                    live = np.nonzero(r["alive"])[0]
                    self._promote(r, int(live[np.argmin(r["cur_mass"][live])]))
                if unfilled:
                    self._topup(r)
                    if r["replan"]:
                        self._replan(r)
                reentry = hub_hit
            self.log(r, marks=len(mark), hub=hub_hit, new=new, reentry=reentry, unfilled=unfilled, dead=dead)


def collect(s, H):
    out = {}
    for r in s.rings:
        o = out.setdefault(r["tag"], dict(fraud=np.zeros(H, int), hub_fraud=np.zeros(H, int), spend=np.zeros(H),
                                          marks=np.zeros(H, int), hub_marks=np.zeros(H, int), new=np.zeros(H, int),
                                          reentry=np.zeros(H, int), t_unfilled=None, t_dead=None, coll=[], k=int(r["k"])))
        c = np.asarray(r["counts"], int).reshape(-1, r["m"]); b = r["born"] - T0
        o["fraud"][b:b + len(c)] += c.sum(1); o["hub_fraud"][b:b + len(c)] += c[:, 0]
        for t, cost in r["spend"]:
            o["spend"][int(t) - T0] += cost
        if r["id"] == r.get("root", r["id"]):
            sm = np.asarray(r["slot_mass"], float); sc = np.asarray(r["slot_cost"], float)
            o.update(first_cost=float(sc.sum()), hub_cost=float(sc[0]), n_funders=int((sm[1:] > 0).sum()),
                     slot_cost=sc.tolist(), feasible=bool(r.get("feasible")), target_reached=r.get("target_reached"))
        if r.get("null"):
            o["coll"] = r["coll"]; o["persons_left"] = int(r["alive"].sum()); o["spare_left"] = r["spare"]
            o["n_replan"] = r["n_replan"]; o["replan_spend"] = r["replan_spend"]
    for tag, evs in s.evlog.items():
        o = out[tag]
        for e in evs:
            i = e["t"] - T0
            o["marks"][i] += e["marks"]; o["hub_marks"][i] += e["hub"]; o["new"][i] += e["new"]; o["reentry"][i] += e["reentry"]
            if e["unfilled"] and o["t_unfilled"] is None:
                o["t_unfilled"] = i
            if e["dead"]:
                o["t_dead"] = i
    for o in out.values():
        for kk in ("fraud", "hub_fraud", "spend", "marks", "hub_marks", "new", "reentry"):
            o[kk] = o[kk].tolist()
    return out


# ---------------- layout: which ring sits in which simulation ----------------
def layout():
    """Returns a list of simulations: dict(name, H, rings=[spec x 8]). One ring per intent."""
    cells = [(p, tau) for p in P_GRID for tau in TAU_GRID]
    fin = []
    for p, tau in cells:
        for rule, P in (("a", 10), ("a", 20), ("a", 50), ("b", 10), ("b", 20)):
            fin.append(dict(kind="null", rule=rule, P=P, p=p, tau=tau))
        if p == 0.1:
            fin.append(dict(kind="null", rule="b", P=50, p=p, tau=tau))
    unl = []
    for p, tau in cells:
        unl.append(dict(kind="free_ring", p=p, tau=tau))
        unl.append(dict(kind="null", rule="a", P=None, p=p, tau=tau))
        unl.append(dict(kind="null", rule="b", P=None, p=p, tau=tau))
    for p, tau in ((0.1, 0), (0.1, 2), (0.1, 10), (0.5, 0), (0.5, 2)):
        unl.append(dict(kind="null", rule="a", P=None, p=p, tau=tau, clean=True))
    assert len(fin) == 48 and len(unl) == 32
    # spread the cells over the simulations so that one simulation does not hold one cell only
    fin = [fin[i] for i in np.random.default_rng(11).permutation(len(fin))]
    unl = [unl[i] for i in np.random.default_rng(12).permutation(len(unl))]
    sims = [dict(name=f"fin{i}", H=120, rings=fin[8 * i:8 * i + 8]) for i in range(6)]
    sims += [dict(name=f"unl{i}", H=40, rings=unl[8 * i:8 * i + 8]) for i in range(4)]
    # multi-context response: the same 10 persons hold one identity in each of the 8 intents
    sims += [dict(name=f"multi_a_tau{tau}", H=120, rings=[dict(kind="null", rule="a", P=10, p=0.1, tau=tau)] * 8) for tau in TAU_GRID]
    sims += [dict(name="multi_b_tau2", H=120, rings=[dict(kind="null", rule="b", P=10, p=0.1, tau=2)] * 8)]
    # attacker that re-plans its purchase after each reorganisation (supplementary, group 4)
    rp = [dict(kind="null", rule="a", P=10, p=0.1, tau=tau, replan=True) for tau in TAU_GRID]
    rp += [dict(kind="null", rule="a", P=10, p=p, tau=2, replan=True) for p in (0.05, 0.5)]
    rp += [dict(kind="null", rule="b", P=10, p=0.1, tau=tau, replan=True) for tau in TAU_GRID]
    sims += [dict(name="replan", H=120, rings=rp)]
    return sims


GROUPS = [["fin0", "fin1", "unl0", "unl1"], ["fin2", "fin3", "unl2", "unl3"], ["fin4", "fin5", "multi_b_tau2"],
          ["multi_a_tau0", "multi_a_tau2", "multi_a_tau10"], ["replan"]]


def key(sp_):
    if sp_["kind"] == "free_ring":
        return f"free_ring|p={sp_['p']}|tau={sp_['tau']}"
    P = "unl" if sp_["P"] is None else sp_["P"]
    return f"null_{sp_['rule']}|P={P}|p={sp_['p']}|tau={sp_['tau']}" + ("|clean" if sp_.get("clean") else "") + ("|replan" if sp_.get("replan") else "")


def run_sim(base, sim, seed, si):
    s = copy.deepcopy(base)
    # slot i sits in intent base_perm[(i + seed) % 8]: over 8 seeds each ring visits every intent once
    bp = np.random.default_rng(4242 + si).permutation(K)
    tgt = {}
    for i, sp_ in enumerate(sim["rings"]):
        k = int(bp[(i + seed) % K])
        if sp_["kind"] == "free_ring":
            r = s.add_ring(k, M, G, tag=i, p_det=sp_["p"], tau=sp_["tau"], scope="ring", reenter=True, topo="star")
        else:
            r = s.add_null(k, i, sp_["p"], sp_["tau"], sp_["rule"], sp_["P"], clean=sp_.get("clean", False),
                           replan=sp_.get("replan", False))
        tgt[r["id"]] = TARGET; r["target"] = TARGET
    s.buy(tgt); s.post_buy()
    for _ in range(sim["H"]):
        for r in s.rings:
            s.target_of.setdefault(r["id"], TARGET)
        s.step()
    out = collect(s, sim["H"])
    return [dict(key=key(sp_), spec=sp_, **out[i]) for i, sp_ in enumerate(sim["rings"])]


def job(args):
    seed, gi = args
    path = os.path.join(OUT, f"raw_seed{seed:02d}_g{gi}.json")
    if os.path.exists(path):
        return path
    t0 = time.time()
    lam = load("calibration.json")["main"]["lambda"]
    Wd = forest_world(seed, lam)
    base = NSim(Wd, "conserved", seed, n_att=N_ATT, tau_open=1.0)
    for _ in range(T0):
        base.step()
    sims = layout(); names = [x["name"] for x in sims]
    res = dict(seed=seed, group=gi, label="SIMULATION SEEDED BY REAL DATA", sims={}, seconds={})
    for nm in GROUPS[gi]:
        t1 = time.time(); si = names.index(nm)
        res["sims"][nm] = dict(H=sims[si]["H"], rings=run_sim(base, sims[si], seed, si))
        res["seconds"][nm] = round(time.time() - t1, 1)
    res["seconds"]["total"] = round(time.time() - t0, 1)
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, default=float)
    os.replace(path + ".tmp", path)
    return path


if __name__ == "__main__":
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    seeds = list(range(int(os.environ.get("A5_SEEDS", 20))))
    groups = [int(g) for g in os.environ.get("A5_GROUPS", "0,1,2,3,4").split(",")]
    tasks = [(sd, g) for sd in seeds for g in groups]
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", 4))) as p:
        for path in p.imap_unordered(job, tasks, chunksize=1):
            print("done", os.path.basename(path), round(time.time() - t0), "s", flush=True)
    print("all done", round(time.time() - t0), "s")
