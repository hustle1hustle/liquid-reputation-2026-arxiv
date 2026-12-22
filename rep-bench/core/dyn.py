"""Dynamic ABM runs: Q2 (predictive validity), Q3 (cold start), Q4 (acquire then defect),
matching quality. Forest = simulation seeded by real data; playground = SYNTHETIC."""
import numpy as np, time, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from worlds import *
from sim import Sim
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr

T0, T1, T2 = 10, 30, 45
SEEDS = list(range(int(os.environ.get("ABM_SEEDS", 20))))
ATT = dict(m=10, member_mass=1.2, spawnF=10, spawnH=3, g=10)   # lt_100 + social 2+ per identity
COMBOS = [(0.2, 10), (1.0, 10), (1.2, 20), (2.0, 100), (2.2, 110)]  # (mass, cost) at c_low=10, c_soc=10


def lam(name="main"):
    return load("calibration.json")[name]["lambda"]


def world(kind, seed, lamname="main", mode="joint"):
    return forest_world(seed, lam(lamname)) if kind == "forest" else playground_world(seed, mass_mode=mode)


def q2_eval(s, snap, rec):
    test = rec[rec[:, 0] >= T1]
    prov = test[:, 2].astype(int); k = test[:, 3].astype(int); y = test[:, 4].astype(int)
    feats = {"standing": snap["r"][prov, k], "activity": snap["hist"][prov].astype(float),
             "degree": snap["deg"][prov].astype(float), "raw_pagerank": snap["raw"][prov]}
    out = {"n_test": int(len(y)), "pos_rate": float(y.mean())}
    if len(np.unique(y)) < 2:
        return out
    for f, v in feats.items():
        out["auc_" + f] = float(roc_auc_score(y, v)); out["ap_" + f] = float(average_precision_score(y, v))
        out["spearman_truep_" + f] = float(spearmanr(v, test[:, 6]).correlation)
    X0 = np.c_[np.log1p(feats["activity"]), np.log1p(feats["degree"]), np.log(feats["raw_pagerank"] + 1e-12)]
    X1 = np.c_[X0, np.log(feats["standing"] + 1e-12)]
    # provider-grouped 2-fold split
    grp = (np.random.default_rng(0).permutation(s.T) % 2)[prov]
    a0, a1 = [], []
    for f in (0, 1):
        tr, te = grp != f, grp == f
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        for X, acc in ((X0, a0), (X1, a1)):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            lr = LogisticRegression(max_iter=500).fit((X[tr] - mu) / sd, y[tr])
            acc.append(roc_auc_score(y[te], lr.decision_function((X[te] - mu) / sd)))
    if a0:
        out["nested_auc_base"] = float(np.mean(a0)); out["nested_auc_plus_standing"] = float(np.mean(a1))
        out["nested_delta"] = out["nested_auc_plus_standing"] - out["nested_auc_base"]
    return out


def snapshot(s):
    W = s.matrix(); r = s.standing(W).copy(); raw = s.raw_pr(W)
    Wb = (W > 0).astype(float)
    deg = np.asarray(Wb.sum(0)).ravel() + np.asarray(Wb.sum(1)).ravel()
    return dict(r=r, raw=raw, deg=deg, hist=s.hist.copy())


def pg_member_mass(mode, budget=1000.0):
    """Playground attackers spend the same USD budget per identity in every mode (c_band = 10)."""
    if mode == "spend":
        return budget / 1000.0
    from q1_static import joint_cost_curve
    sg, c = joint_cost_curve(10)
    return float(sg[np.nonzero(c <= budget)[0].max()])


def job_main(args):
    kind, seed, rule, attack, lamname, mode, kappa = args
    Wd = world(kind, seed, lamname, "spend" if mode == "spend" else "joint")
    att = dict(ATT)
    if kind == "playground":
        att["member_mass"] = pg_member_mass(mode)
    s = Sim(Wd, rule=rule, w=0.5, seed=seed, n_att=50, kappa=kappa, p_det=0.1, tau=3)
    k = int(np.random.default_rng(700 + seed).integers(K))
    snap = None
    for t in range(T2):
        if attack and t == T0:
            s.add_coalition(k, **att)
        if t == T1:
            snap = snapshot(s)
        s.step()
    rec = s.rec()
    post = rec[rec[:, 0] >= T0]
    out = dict(kind=kind, seed=seed, rule=rule, attack=attack, lam=lamname, mode=mode, kappa=kappa, k=k,
               match_truep=float(post[:, 6].mean()), match_success=float(post[:, 4].mean()),
               frac_to_attackers=float(post[:, 5].mean()),
               match_truep_intent_k=float(post[post[:, 3] == k, 6].mean()),
               frac_to_attackers_intent_k=float(post[post[:, 3] == k, 5].mean()))
    if kind == "playground":
        a_req = s.arch[post[:, 1].astype(int)]; a_pro = s.arch[post[:, 2].astype(int)]
        out["match_archfit"] = float(s.fit[a_req, a_pro].mean())
        out["match_same_arch"] = float((a_req == a_pro).mean())
    if attack:
        c = s.coalitions[0]
        out["attacker_selections"] = int(sum(c["n_sel"])); out["revoked_round"] = c["revoke_at"]
    out.update({"q2_" + a: b for a, b in q2_eval(s, snap, rec).items()})
    return out


def job_q3(args):
    kind, seed, whitewash, eps, gate = args
    Wd = world(kind, seed)
    s = Sim(Wd, rule="b", w=0.5, seed=seed, n_new=10, n_att=600, eps=eps, p_det=0.1, tau=3, fresh_gate=gate)
    rng = np.random.default_rng(800 + seed); k = int(rng.integers(K))
    ranks, new, wwc, spend = [], None, [], 0.0
    inc_hist = None
    for t in range(T0 + 40):
        if t == T0:
            s.standing()
            elig = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
            top = elig[np.argsort(-s.r[elig, k])[:20]]
            inc_hist = dict(median_top20=float(np.median(s.hist[top])), median_all=float(np.median(s.hist[elig])))
            new = s.add_newcomers(10, k, Q=0.95, mass=1.2)
        if whitewash and t >= T0:
            live = [c for c in s.coalitions if not c["revoked"]]
            if not live:
                c = s.add_coalition(k, m=5, member_mass=1.2, spawnF=10, spawnH=3, g=0)
                if c is not None:
                    spend += 6 * 20.0; wwc.append(t)
        s.step()
        if new is not None:
            rk, n_el = s.rank_in(new, k)
            ranks.append(rk.tolist())
    ranks = np.array(ranks)            # rounds x newcomers (rank measured after each round's update)
    n_el = int((s.provider & s.active & s.claims[:, k]).sum())
    top1 = max(1, int(np.ceil(0.01 * n_el)))
    def ttt(th):
        hit = ranks <= th
        return [int(np.argmax(h)) + 1 if h.any() else None for h in hit.T]
    rec = s.rec(); post = rec[rec[:, 0] >= T0]
    sel_new = np.isin(post[:, 2], new).sum()
    pool = int(((s.hist < 5) & (s.mass >= gate) & s.provider & s.active & s.claims[:, k]).sum())
    return dict(kind=kind, seed=seed, whitewash=whitewash, eps=eps, gate=gate, fresh_pool_end=pool, k=k, n_elig=n_el, top1_rank=top1,
                rank_traj_median=np.median(ranks, 1).tolist(), rank_traj_best=ranks.min(1).tolist(),
                ttt_top20=ttt(20), ttt_top1=ttt(top1), incumbent_hist=inc_hist,
                newcomer_selections=int(sel_new), whitewash_coalitions=len(wwc), whitewash_spend=spend,
                frac_to_attackers_k=float(post[post[:, 3] == k, 5].mean()))


def job_q4(args):
    kind, seed = args
    Wd = world(kind, seed)
    s = Sim(Wd, rule="b", w=0.5, seed=seed, n_att=50, p_det=0.0, tau=0)
    k = int(np.random.default_rng(600 + seed).integers(K))
    for t in range(T0):
        s.step()
    m = 10
    c = s.add_coalition(k, m=m, member_mass=0.0, spawnF=10, spawnH=3, g=10)
    nodes = c["nodes"]; mult = rule_mult("b", 0.5, 10, 3)
    def set_mass(x):
        s.mass[nodes[:m + 1]] = x; s.mass[nodes[m + 1]] = (mult - 1) * x * (m + 1)
    def honest_rank(x):
        set_mass(x); s.standing()
        elig = np.nonzero(s.provider & s.active & s.claims[:, k] & (s.coal < 0))[0]
        return 1 + int(np.sum(s.r[elig, k] > s.r[c["target"], k]))
    lo, hi = 0.0, 2.2
    if honest_rank(hi) > 3:
        x = hi
    else:
        for _ in range(12):
            mid = (lo + hi) / 2
            if honest_rank(mid) <= 3: hi = mid
            else: lo = mid
        x = hi
    rank_acq = honest_rank(x)
    cost = (m + 1) * min(cst for ms, cst in COMBOS if ms >= x - 1e-12)
    s.coalitions[0]["n_sel"] = []
    for t in range(40):
        s.step()
    return dict(kind=kind, seed=seed, k=k, member_mass=float(x), rank_acquired=rank_acq, C=float(cost), m=m,
                n_sel=c["n_sel"])


if __name__ == "__main__":
    which = sys.argv[1]
    t0 = time.time()
    jobs = []
    if which == "forest_main":
        jobs = [("forest", sd, r, a, "main", "joint", 0.0) for sd in SEEDS for r in "abc" for a in (False, True)]
        jobs += [("forest", sd, "b", False, "timing_adjusted", "joint", 0.0) for sd in SEEDS]
        fn = job_main
    elif which == "playground_main":
        jobs = [("playground", sd, "b", a, "x", md, kp) for sd in SEEDS for a in (False, True)
                for md, kp in (("spend", 0.0), ("joint", 0.0), ("joint", 5.0))]
        jobs += [("playground", sd, r, a, "x", "joint", 5.0) for sd in SEEDS for r in "ac" for a in (False, True)]
        fn = job_main
    elif which == "q3":
        cfg = [(False, 0.05, 0.0), (True, 0.05, 0.0), (False, 0.05, 1.0), (True, 0.05, 1.0)]
        jobs = [(kd, sd, ww, e, gt) for kd in datapaths.worlds() for sd in SEEDS for ww, e, gt in cfg]
        fn = job_q3
    elif which == "q4":
        jobs = [(kd, sd) for kd in datapaths.worlds() for sd in SEEDS]
        fn = job_q4
    if len(sys.argv) > 2:
        jobs = jobs[:int(sys.argv[2])]
    with Pool(int(os.environ.get("NPROC", 10))) as p:
        res = p.map(fn, jobs, chunksize=1)
    dump(f"raw_dyn_{which}.json", {"label_forest": "simulation seeded by real data", "label_playground": "SYNTHETIC",
                                   "runs": res})
    print(which, "done", time.time() - t0)
