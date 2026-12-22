"""Deterministic tests for the joint simulator's switches on a tiny hand-built world (SYNTHETIC, no data).

    python -B test_joint.py        (exit code 0 = all pass)
Checks: R1 gates seeds and bans no provider; R2 marks exclude in one context only and zero the seed there;
exploration draws obey eligibility; the graph mark reaches an honest funder above theta and not below;
R2 off revokes only the caught identity; re-entered identities carry the arrival label; exogenous draws are
coupled across conditions; the attribution shares sum to one.
"""
import sys, copy, os, json
import numpy as np
import joint_sim as js
from joint_sim import JointSim, K

FAILS = []


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


def toy_world(N=40, seed=0):
    rng = np.random.default_rng(seed)
    par = np.r_[-1, rng.integers(0, np.arange(1, N))]           # random recursive tree
    child = np.arange(1, N); parent = par[1:]
    theta = rng.dirichlet(np.ones(K), size=N); theta[:, 0] += 1.0; theta /= theta.sum(1, keepdims=True)
    claims = theta >= 0.1; claims[:, 0] = True
    mass = np.where(np.arange(N) % 3 == 0, 2.2, np.where(np.arange(N) % 3 == 1, 1.2, 0.0))
    fan = np.zeros(N, int); fan[:6] = 2
    depth = np.ones(N, int)
    return dict(kind="toy", N=N, mass=mass.astype(float), theta=theta, claims=claims, skill=np.ones((N, K)),
                Q=rng.uniform(0.3, 0.9, N), arch=np.zeros(N, int), fit=np.ones((1, 1)),
                src=np.r_[child, parent], dst=np.r_[parent, child], wt=np.ones(2 * (N - 1)),
                hist=np.zeros(N, int), fan=fan, depth=depth, profile=None, R=60)


def base(seed=0):
    s = JointSim(toy_world(seed=seed), seed, n_att=400)
    s.k_new = 0
    for _ in range(3):
        s.step()
    new = s.add_newcomers(3, 0, Q=0.95, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True; s.new = new
    s.diag = {}
    return s


def test_r1():
    s = base(); N, S = s.N, s.S
    check("toy world has honest sub-agents", S > 0)
    s.r1 = False; q0 = s.seed_vec()
    s.r1 = True; q1 = s.seed_vec()
    lo = np.nonzero((s.mass[:N] > 0) & (s.mass[:N] < 2))[0]; hi = np.nonzero(s.mass[:N] >= 2)[0]
    check("R1 zeroes the seed of principals below mass 2", np.all(q1[lo] == 0) and np.any(q0[lo] > 0))
    check("R1 keeps the seed of principals at mass >= 2", np.allclose(q1[hi], q0[hi]))
    sub = np.arange(N, N + S); own = s.owner[sub]
    check("R1 gates sub-agents by their principal",
          np.all(q1[sub[s.mass[own] < 2]] == 0) and np.allclose(q1[sub[s.mass[own] >= 2]], q0[sub[s.mass[own] >= 2]]))
    s.r1 = False; e0 = [s.elig(k) for k in range(K)]
    s.r1 = True; e1 = [s.elig(k) for k in range(K)]
    check("R1 bans no provider (eligible set unchanged)", all(np.array_equal(x, y) for x, y in zip(e0, e1)))
    check("newcomers at mass 1.2 are unseeded under R1", np.all(s.seed_vec()[s.new] == 0))


def test_mark_scope():
    s = base(); i = int(np.nonzero(s.claims[:s.N, 0] & s.claims[:s.N, 1:].any(1) & (s.mass[:s.N] > 0))[0][0])
    k2 = int(np.nonzero(s.claims[i, 1:])[0][0]) + 1
    s.marked[i, 0] = True
    q = s.seed_vec(); subs = np.nonzero(s.owner == i)[0]
    check("marked person is not eligible in the marked context", i not in s.elig(0))
    check("marked person stays eligible in another context", i in s.elig(k2))
    check("marked person's facts seed nothing in the marked context (own node and sub-agents)", np.all(q[subs, 0] == 0))
    check("marked person's facts still seed another context", q[i, k2] > 0)


def test_exploration_obeys_eligibility():
    s = base(); s.policy = "thompson"; s.live = True; s.go_live(5)
    el0 = s.elig(0)
    s.marked[el0[:5], 0] = True; s.active[el0[5]] = False
    r = s.standing(); el = s.elig(0)
    bad = set(el0[:6].tolist())
    picks = []
    for _ in range(30):
        rq = np.arange(40); req = s.prng.choice(np.nonzero(s.is_person & s.active)[0], size=40)
        picks.append(s._select_capped(0, rq, req, el, r, s.prng))
    picks = np.concatenate(picks); picks = picks[picks >= 0]
    check("Thompson draws only eligible providers", np.isin(picks, el).all() and not bad & set(picks.tolist()))
    check("arrival-labelled newcomers are drawn by Thompson", np.isin(picks, s.new).any())


def test_graph_mark_and_r2():
    for r2 in (False, True):
        s = base(); s.r2 = r2; s.tau = 0
        r = s.enter_ring(0); s.standing()
        hub = int(r["mem"][0]); holders = sorted(set(int(v) for v in s.s_src[-1][-r["g"]:]))
        sh = s.person_shares(hub, 0)
        check(f"[r2={int(r2)}] attribution shares sum to one", abs(sh.sum() - 1) < 1e-6)
        old = r["mem"].copy(); r["rev_at"][0] = s.t
        s._revocations()
        if not r2:
            check("R2 off: only the caught identity is replaced",
                  r["mem"][0] != old[0] and np.array_equal(r["mem"][1:], old[1:]) and not s.marked.any())
        else:
            ev = r["events"][-1]
            hm = r.get("honest_marked", set())
            check("R2 on: caught person marked in its context", s.marked[old[0], 0])
            check("R2 on: honest persons marked iff share >= theta",
                  hm == set(int(i) for i in np.nonzero((s.coal < 0) & (sh >= js.THETA))[0]))
            check("R2 on: funding ring persons with share >= theta are replaced",
                  all((r["mem"][j] != old[j]) == bool(sh[old[j]] >= js.THETA or j == 0) for j in range(r["m"])))
            check("R2 on: recorded honest count at theta matches the applied mark", ev["honest_ge"][str(js.THETA)] == len(hm))
            check("R2 on: marked honest persons are out of the pool in that context only",
                  all(i not in s.elig(0) for i in hm))
        check(f"[r2={int(r2)}] re-entered identity carries the arrival label and the optimistic prior",
              s.is_new[r["mem"][0]] and abs(s._prior_mean(np.array([r["mem"][0]]), 0, s.standing())[0] - 0.9) < 1e-12)
        check(f"[r2={int(r2)}] attack-edge holders exist in the toy ring", len(holders) > 0)


def test_coupling():
    b = base(); a = copy.deepcopy(b); c = copy.deepcopy(b)
    a.policy = "standing"; c.policy = "thompson"; c.r1 = True; a.live = c.live = True; a.go_live(2); c.go_live(2)
    a.enter_ring(0); c.r2 = True; c.enter_ring(0)
    a.step(); c.step()
    check("requesters, intents and outcome uniforms are identical across conditions",
          all(np.array_equal(x, y) for x, y in zip(a._last, c._last)))


def test_honest_funder_above_threshold():
    """A hand-built case where an honest holder funds a ring spoke: its share must be computed and marked."""
    s = base(); s.r2 = True; s.tau = 0
    r = s.enter_ring(0); s.standing()
    spoke = int(r["mem"][1])
    sh = s.person_shares(spoke, 0)
    hon = np.nonzero((s.coal < 0) & (sh >= js.THETA))[0]
    r["rev_at"][1] = s.t; s._revocations()
    check("an honest person above theta for a caught spoke is marked (if any exists in the toy)",
          set(hon.tolist()) <= r.get("honest_marked", set()))


def test_extensions():
    # TrustRank open seeds: indicator of mass >= tau_open (1 off, 2 on); sub-agents never seeds
    s = base(); s.ranker = "tr"; N = s.N
    s.r1 = False; q0 = s.seed_vec()[:, 0]; s.r1 = True; q1 = s.seed_vec()[:, 0]
    check("TrustRank R1 off seeds persons with mass >= 1, as an indicator", np.array_equal(q0[:N] > 0, s.mass[:N] >= 1) and set(np.unique(q0)) <= {0.0, 1.0})
    check("TrustRank R1 on seeds persons with mass >= 2 only", np.array_equal(q1[:N] > 0, s.mass[:N] >= 2))
    check("TrustRank: sub-agents are never seeds", np.all(q0[N:N + s.S] == 0))
    # zero-spend returner
    s = base(); s.r1 = False; r = s.enter_ring(0, "zero")
    check("zero-spend returner buys nothing and has no attack edges", sum(c for _, c in r["spend"]) == 0 and not s.ae.any())
    # evasion ring: funders do not serve and each funder's share of the hub's standing stays below theta
    s = base(); r = s.enter_ring(0, "evasion")
    sh = s.person_shares(int(r["mem"][0]), 0)
    check("evasion ring: funders are not providers", not s.provider[r["mem"][1:]].any() and s.provider[r["mem"][0]])
    check("evasion ring: every funder share < 0.05", np.all(sh[r["mem"][1:]] < js.THETA))
    s.r2 = True; s.tau = 0; old = r["mem"].copy(); r["rev_at"][0] = s.t; s._revocations()
    check("evasion ring: a hub catch under R2 replaces the hub only", r["mem"][0] != old[0] and np.array_equal(r["mem"][1:], old[1:]))
    # arrivals-included subsample: re-entered identities join the subset; incumbents fixed
    s = base(); s.k_new = 0; s.draw_subsets(); s.policy = "sub_ts"; s.live = True; s.go_live(3)
    r = s.enter_ring(0, "ring"); old = r["mem"].copy(); r["rev_at"][:] = s.t; s._revocations()
    el = s.elig(0); st = s.standing()
    picks = np.concatenate([s._select_capped(0, np.arange(30), s.prng.choice(s.new, 30), el, st, s.prng) for _ in range(20)])
    inc = set(s.sub_inc[0].tolist())
    pool = inc | set(el[s.is_new[el]].tolist())
    check("subsample: re-entered ring identities and newcomers are in the explored pool",
          set(r["mem"].tolist()) <= pool and set(s.new.tolist()) <= pool and np.isin(r["mem"], picks).any())
    check("subsample: fixed incumbents are not arrivals", not any(s.is_new[i] for i in inc))


def test_voluntary():
    s = base(); s.policy = "thompson"; s.live = True; s.go_live(30); s.draw_subsets()
    r = s.enter_ring(0, "zero_ww1")
    for _ in range(25):
        s.step()
    s._voluntary()          # abandonment happens at the start of the next round
    check("voluntary whitewasher re-registers after its first fraud, without any mark",
          r["n_vol"] > 0 and not s.marked.any() and all(s.nfr[r["mem"][j]] < 1 or r["rev_at"][j] >= 0 for j in range(r["m"]) if r["alive"][j]))
    check("fresh-pool log has one entry per live round", len(s.lg["fresh_inc_k"]) == 25 == len(s.lg["sel_fresh_inc_k"]))


# ---------------- Run A (2026-12-04): repeat-deal feedback, record, repeat-deal standing, deal logs ----------------
def _strip(o):
    return json.loads(json.dumps(o, default=float))


def test_regression_toy():
    """Default flags (r = 0, standing ranker) reproduce run_condition outputs recorded BEFORE the Run A edits."""
    import make_toy_fixture as mf
    fx = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "toy_fixture_pre_runA.json")))
    now = mf.fingerprint()
    same = len(now) == len(fx) and all(all(a.get(k) == b[k] for k in b) for a, b in zip(now, fx))
    check("regression: default flags reproduce the pre-Run-A toy outputs exactly (12 conditions, every stored key)", same)
    b = base(0); b.draw_subsets()
    o0 = _strip(js.run_condition(b, 0, 1, 1, 0, 15)); o1 = _strip(js.run_condition(b, 0, 1, 1, 0, 15, rdelay=0))
    check("regression: explicit r = 0 equals the default", o0 == o1)


def test_regression_forest():
    """Optional (JOINT_REGRESSION_DIR = dir of stored joint_s*_tau2.json, plus REP_BENCH_DATA_DIR): one stored cell."""
    d = os.environ.get("JOINT_REGRESSION_DIR")
    if not d:
        print("skip regression on the forest world (set JOINT_REGRESSION_DIR)")
        return
    from common import load
    from worlds import forest_world
    st = json.load(open(os.path.join(d, "joint_s00_tau2.json")))
    ref = [r for r in st["runs"] if (r["r1"], r["r2"], r["r3"], r["ring"]) == (0, 1, 1, 1)][0]
    bse = js.setup_common(forest_world(0, load("calibration.json")["main"]["lambda"]), 0)
    o = _strip(js.run_condition(bse, 0, 1, 1, 2, 200))
    import analyze_runA as AR      # recursive comparison on the stored keys (later bookkeeping added keys only)
    check("regression: forest seed 0, tau 2, R2 on, Thompson-all reproduces the stored cell (every stored key)", AR.subset_eq(ref, o))


def test_feedback_window():
    b = base(0); b.draw_subsets()
    a = copy.deepcopy(b); c = copy.deepcopy(b)
    for s_, r_ in ((a, 0), (c, 5)):
        s_.policy = "thompson"; s_.live = True; s_.go_live(20); s_.rdelay = r_; s_.enter_ring(0)
    S0, F0, E0 = c.S_obs.copy(), c.F_obs.copy(), c.ew.copy()
    a.step(); c.step()
    check("window: requesters, intents and uniforms identical at r = 0 and r = 5",
          all(np.array_equal(x, y) for x, y in zip(a._last, c._last)))
    check("window: r = 5 shows nothing to the learner in the round of the deal",
          np.array_equal(c.S_obs, S0) and np.array_equal(c.F_obs, F0) and np.array_equal(c.ew, E0) and len(c.fb_queue) == 1)
    check("window: deal counts (hist) are immediate at r = 5", np.array_equal(a.hist, c.hist))
    req, prov, intent, ret = c.fb_queue[0][1:]
    d0 = c.S_obs.sum() + c.F_obs.sum()
    for _ in range(5):
        c.step()
    check("window: the first round's returns are applied at the end of round t + r",
          c.S_obs.sum() + c.F_obs.sum() - d0 == len(prov) and len(c.fb_queue) == 5)
    fr = c.coal[prov] >= 0
    check("window: no return after a fraud", not ret[fr].any())


def test_record():
    s = base(0); s.policy = "thompson"; s.live = True; s.go_live(20); r = s.enter_ring(0)
    for _ in range(10):
        s.step()
    check("record: ring identities hold no repeat-deal record (a fraud never returns)", s.h_rec[r["mem"], :].sum() == 0)
    pv = np.nonzero(s.provider[:s.N] & (s.coal[:s.N] < 0))[0][0]
    src = np.concatenate(s.s_src); dst = np.concatenate(s.s_dst)
    nb = set(src[dst == pv].tolist()) | set(dst[src == pv].tolist())
    adj = [i for i in nb if i < s.N and i != pv]
    far = [i for i in range(s.N) if i not in nb and i != pv]
    h0 = s.h_rec[pv, 0]
    s._record(np.array([adj[0], far[0], pv]), np.array([pv, pv, pv]), np.array([0, 0, 0]), np.array([True, True, True]))
    check("record: counts an independent counterparty only (not an adjacent one, not the provider itself)",
          s.h_rec[pv, 0] - h0 == 1 and len(adj) > 0)


def test_rd_ranker():
    s = base(0); s.ranker = "rd"
    q = s.seed_vec()
    check("rd ranker: seed = repeat-deal record per context", np.allclose(q, s.h_rec * s.active[:, None]))
    i = int(np.argmax(s.h_rec[:, 0])); s.marked[i, 0] = True
    check("rd ranker: a marked person's record seeds nothing in that context", s.seed_vec()[i, 0] == 0 and s.h_rec[i, 0] > 0)
    s.marked[i, 0] = False
    r = s.enter_ring(0)
    check("rd ranker: the ring buys nothing (facts seed nothing)", sum(c for _, c in r["spend"]) == 0 and len(r["mem"]) == js.M_RING)


def test_deal_logs():
    b = base(0); b.draw_subsets()
    o = js.run_condition(b, 0, 0, 1, 2, 40)
    nd = np.asarray(o["new_deals_bin"])
    check("logs: newcomer deals per bin sum to their selections", np.array_equal(nd.sum(1), np.asarray(o["new_sel"])))
    check("logs: newcomer repeat deals <= deals", (np.asarray(o["new_ret_bin"]) <= nd).all())
    wn = np.asarray(o["wh_n"]); wd = np.asarray(o["wh_deals"])
    check("logs: W(h) bins cover the honest providers in k and their deals", wn.shape == (2, 6) and wn.sum() > 0 and wd.sum() > 0)


if __name__ == "__main__":
    test_r1(); test_mark_scope(); test_exploration_obeys_eligibility(); test_graph_mark_and_r2(); test_coupling()
    test_honest_funder_above_threshold(); test_extensions(); test_voluntary()
    test_regression_toy(); test_regression_forest(); test_feedback_window(); test_record(); test_rd_ranker(); test_deal_logs()
    print("FAILED:" if FAILS else "all pass", FAILS if FAILS else "")
    sys.exit(1 if FAILS else 0)
