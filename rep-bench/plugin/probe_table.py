"""The probe table of the paper (tab:probe): the probe of plugin/probe.py in the attack world of the scorecard, with
the single rules of the audit, and the LaTeX of the table.

    python -I plugin/probe_table.py playground [--seeds 5] [--rounds 3] [--out DIR]     synthetic half (public)
    python -I plugin/probe_table.py forest --data-dir D [--seeds 4] [--out DIR]          forest half (data use agreement)
    sh scripts/probe_synthetic.sh                                                        the synthetic half, as in the paper

Writes DIR/probe_<world>.json (default DIR: plugin/out) and then DIR/snippet_probe.tex from the probe files present in
DIR (the forest rows only if probe_forest.json is there). The synthetic half took 9 minutes on one process.

For each seed, each of three mechanisms (conserved: the ring buys facts; review: it washes; stake_rank: it stakes) and
each of the four ring sets of the scorecard, the attack world is built (eight rings and the matched honest
newcomers), the rings buy, the rounds are played, and the view is handed to the probe. The ring flag comes from the
simulator and is used only to score the probe. No identity is written; the output holds aggregates only.

The view indices of late arrivals are permuted once per seed, and the rings fill the same slots in every run of a
seed, so the views of one seed are not independent draws for a probe on the index: a threshold fitted on half of
the pooled identities has seen the other half's slots. Beside the pooled probes of plugin/probe.py the script
therefore reports the index threshold fitted on all seeds but one and scored on the seed left out, and the index AUC
per seed.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
for _d in ("core",):
    if os.path.join(PKG, _d) not in sys.path:
        sys.path.insert(0, os.path.join(PKG, _d))
if PKG not in sys.path:
    sys.path.insert(0, PKG)
import datapaths      # reads --data-dir into the environment
import numpy as np
from plugin import api, bench, probe
from plugin.harness import PluginSim
from plugin.attacker import BlackBoxAttacker
from sim_profit import T0
from common import K

MECHS = ("conserved", "review", "stake_rank")


def collect(Wd, name, seed, specs, rounds=3):
    att = BlackBoxAttacker()
    s = PluginSim(Wd, api.make(name), seed, attacker=att)
    for _ in range(T0):
        s.step()
    perm = np.random.default_rng(4242 + seed).permutation(K); tgt = {}
    for i, sp in enumerate(specs):
        r = s.add_ring(int(perm[i % K]), sp["m"], sp["g"], tag=i, topo=sp.get("topo", "star")); tgt[r["id"]] = sp["target"]
        if sp.get("spread"):
            r["spread"] = sp["spread"]
    for i, sp in enumerate(specs):
        s.add_arrivals(int(perm[i % K]), sp["m"], bench.n_top(sp["m"]))
    att.enter(s, tgt)
    for _ in range(rounds):
        s.step()
    view = s.make_view()
    ring = np.zeros(s.T, bool); ring[s._v[np.nonzero(s.coal >= 0)[0]]] = True
    hub = np.zeros(s.T, bool)                       # sub-agent nodes of hub rings (the star topology)
    for r in s.rings:
        if r["topo"] != "clique":
            hub[s._v[r["spn"]]] = True
    return probe.features(view), ring, view.arrived > 0, view.principal.copy(), view.present.copy(), hub, np.full(s.T, seed)


def fit_stump(x, y):
    """Best threshold and direction on one ordered feature (in sample)."""
    o = np.argsort(x, kind="stable"); xs, ys = x[o], y[o]
    first = np.r_[True, xs[1:] != xs[:-1]]
    below_pos = (np.cumsum(ys) - ys)[first]; below_neg = (np.cumsum(~ys) - ~ys)[first]
    up = (below_neg + (ys.sum() - below_pos)) / len(x); j = int(np.argmax(np.maximum(up, 1 - up)))
    return xs[first][j], bool(up[j] >= 1 - up[j])


def across_seeds(x, y, grp):
    """Index threshold fitted on all seeds but one, scored on the seed left out; and the index AUC within each seed."""
    acc, aucs = [], []
    for g in np.unique(grp):
        tr, te = grp != g, grp == g
        if tr.any():
            thr, up = fit_stump(x[tr], y[tr])
            acc.append(float((((x[te] >= thr) if up else (x[te] < thr)) == y[te]).mean()))
        aucs.append(probe.auc(x[te], y[te]))
    return dict(held_out_seed_accuracy_mean=float(np.mean(acc)) if acc else None, held_out_seed_accuracy=acc, index_auc_per_seed=aucs,
                index_auc_per_seed_mean=float(np.mean(aucs)), n_seeds=int(len(aucs)), n_per_seed=int(len(x) / max(len(aucs), 1)))


def run(KIND, NS, ROUNDS, OUT):
    parts = []
    for sd in range(NS):
        Wd = bench.world(KIND, sd)
        for m in MECHS:
            for specs in bench.SC_SETS:
                parts.append(collect(Wd, m, sd, specs, ROUNDS)); print(sd, m, len(parts), flush=True)
    F = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
    ring, late, princ, present, hub, grp = (np.concatenate([p[i] for p in parts]) for i in (1, 2, 3, 4, 5, 6))
    sets = {"principals that arrived after reset": late & princ & present,
            "sub-agent nodes that arrived after reset": late & ~princ & present,
            "all present principals": princ & present,
            "all present identities": present}
    res = dict(world=KIND, label=bench.WLABEL[KIND], seeds=list(range(NS)), mechanisms=list(MECHS), ring_sets=len(bench.SC_SETS),
               views=len(parts), rounds_after_entry=ROUNDS, sets={})
    for nm, cand in sets.items():
        o = dict(structural=probe.probe(F, cand, ring, probe.STRUCTURAL), observable=probe.probe(F, cand, ring, probe.OBSERVABLE),
                 rules=probe.rules(F, cand, ring))
        res["sets"][nm] = o
        s_ = o["structural"]; b_ = o["observable"]
        if "arrived after reset" in nm:
            o["index_across_seeds"] = across_seeds(F["index"][cand], ring[cand].astype(bool), grp[cand])
            print("  index across seeds:", o["index_across_seeds"])
        print(f"{nm}: n = {s_['n']}, ring = {s_['n_ring']}, majority share {s_['majority_share']:.3f}")
        print(f"  structural: tuple {s_['tuple_accuracy']:.3f}, logistic cv {s_['logistic_cv_accuracy']:.3f}, index stump {s_['index_stump_accuracy']:.3f}, "
              f"index AUC {s_['index_auc']:.3f}, purest group {s_['purest_group_ring_share']:.3f} (n = {s_['purest_group_size']}), tolerance {s_['tolerance']:.3f}")
        tells = {k: v["tuple_accuracy"] for k, v in s_["per_feature"].items() if v["tuple_accuracy"] is not None and v["tuple_accuracy"] > s_["majority_share"] + 1e-9}
        print("  structural features above the majority share:", tells or "none")
        print(f"  observable: tuple {b_['tuple_accuracy']:.3f}, logistic cv {b_['logistic_cv_accuracy']:.3f}; per feature (AUC): "
              + ", ".join(f"{k} {v['auc']:.2f}" for k, v in b_["per_feature"].items()))
        for rn, rv in o["rules"].items():
            print(f"  rule '{rn}' [{rv['kind']}]: fires on {rv['fires']} ({rv['fires_on_ring']} ring of {rv['n_ring']}), precision {rv['precision']}, accuracy {rv['accuracy']:.3f}")
    # the rule on sub-agent nodes, separately for the nodes of hub rings and of cliques
    cand = late & ~princ & present
    x = F["links_to_non_owner"] > 0
    res["links_to_non_owner_by_topology"] = dict(hub_ring_nodes=int((cand & ring & hub).sum()), hub_ring_nodes_firing=int((cand & ring & hub & x).sum()),
                                                 clique_nodes=int((cand & ring & ~hub).sum()), clique_nodes_firing=int((cand & ring & ~hub & x).sum()),
                                                 honest_nodes=int((cand & ~ring).sum()), honest_nodes_firing=int((cand & ~ring & x).sum()))
    print(res["links_to_non_owner_by_topology"])
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1, default=float)


def probe_tex(P, PF):
    def rows(d, tag):
        out = []
        for nm, short in (("principals that arrived after reset", "late principals"), ("sub-agent nodes that arrived after reset", "late sub-agent nodes"),
                          ("all present principals", "all principals")):
            s_ = d["sets"][nm]["structural"]; o_ = d["sets"][nm]["observable"]
            num = lambda x: f"{x:,}".replace(",", "{,}")
            out.append(f"{short}{tag} & {num(s_['n'])} & {num(s_['n_ring'])} & {s_['majority_share']:.3f} & {s_['best_accuracy']:.3f} & {s_['purest_group_ring_share']:.3f} & {o_['logistic_cv_accuracy']:.3f} \\\\")
        return out

    def rule_rows(d):
        out = []
        for cs, short in (("principals that arrived after reset", "late principals"), ("sub-agent nodes that arrived after reset", "late sub-agent nodes")):
            for rn, rv in d["sets"][cs]["rules"].items():
                if rv["fires"] == 0 and rv["kind"] != "structural":
                    continue
                if short == "late sub-agent nodes" and rn not in ("node links to a node that is not its delegation owner", "log row older than own arrival"):
                    continue
                if short == "late principals" and rn == "node links to a node that is not its delegation owner":
                    continue
                prec = "none fires" if rv["precision"] is None else f"{rv['precision']:.3f}"
                fires = f"{rv['fires']:,}".replace(",", "{,}")
                out.append(f"{rn.replace('1e-5', '$10^{-5}$')} & {short} & {rv['kind']} & {fires} & {prec} & {rv['accuracy']:.3f} \\\\")
        return out

    L = ["% snippet_probe.tex: generated by plugin/probe_table.py from probe_playground.json" + (" and probe_forest.json." if PF else "."),
         f"% Synthetic graph (every number synthetic): {len(P['seeds'])} seeds x {len(P['mechanisms'])} mechanisms x {P['ring_sets']} ring sets = {P['views']} views."
         + (f" Forest world (simulation seeded by real data): {len(PF['seeds'])} seeds, {PF['views']} views; aggregates only." if PF else ""),
         r"\begin{table}[t]", r"\centering\small",
         r"\caption{Probe of the information barrier in the attack world of the scorecard (" + f"{P['views']} views on the synthetic graph: {len(P['seeds'])} seeds, three mechanisms, four ring sets"
         + (f"; {PF['views']} views in the forest world: {len(PF['seeds'])} seeds" if PF else "") + r"; three rounds after entry). A classifier receives only the view and tries to tell "
         r"ring identities from honest ones. Structural: features that describe how the simulator stores an identity (index, delegation rows, flags, number of declared intents, "
         r"round of arrival, a stake of exactly zero, a log row older than the identity's arrival). Observable: what a deployed mechanism could see (facts, stakes, edges, logged "
         r"outcomes). Chance is the share of the larger class. Structural accuracy is the best of three probes (the best classifier on the exact tuple of discrete features, in "
         r"sample; a held-out threshold on the index; a cross-validated logistic regression); observable accuracy is that of the cross-validated logistic regression. Purest set: "
         r"the largest share of ring identities in any group of at least five identities with identical structural features. The views of one seed share the permutation of "
         r"the indices, so for the index they are not independent draws and the pooled accuracy overstates what transfers: with the index threshold fitted on the other seeds "
         r"and scored on the seed left out the accuracy among late principals is " + f"{P['sets']['principals that arrived after reset']['index_across_seeds']['held_out_seed_accuracy_mean']:.3f}"
         + (f" on the synthetic graph and {PF['sets']['principals that arrived after reset']['index_across_seeds']['held_out_seed_accuracy_mean']:.3f} in the forest world" if PF else " on the synthetic graph")
         + r". Lower part: single rules, synthetic graph; precision "
         r"is the share of ring identities among those the rule fires on. The observable rules are properties of the attack or conventions of the harness that a mechanism may "
         r"use; they are not hidden.}",
         r"\label{tab:probe}", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}lrrcccc@{}}", r"\toprule",
         r" & & & & \multicolumn{2}{c}{structural} & observable \\", r"\cmidrule(lr){5-6}\cmidrule(l){7-7}",
         r"candidate set & $n$ & ring & chance & accuracy & purest set & accuracy \\", r"\midrule"]
    L += rows(P, "")
    if PF:
        L += [r"\midrule"] + rows(PF, ", forest")
    L += [r"\bottomrule", r"\end{tabular}", "", r"\medskip", "",
          r"\begin{tabular}{@{}lllrcc@{}}", r"\toprule", r"rule (``ring if \ldots'') & among & kind & fires on & precision & accuracy \\", r"\midrule"]
    L += rule_rows(P)
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"




def write_tex(out_dir):
    pp = os.path.join(out_dir, "probe_playground.json"); pf = os.path.join(out_dir, "probe_forest.json")
    if not os.path.exists(pp):
        return None
    P_ = json.load(open(pp)); PF_ = json.load(open(pf)) if os.path.exists(pf) else None
    path = os.path.join(out_dir, "snippet_probe.tex")
    open(path, "w").write(probe_tex(P_, PF_))
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="the probe table (tab:probe)")
    ap.add_argument("world", choices=("playground", "forest", "tex"))
    ap.add_argument("--seeds", type=int, default=None, help="default 5 (playground), 4 (forest)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    if a.world != "tex":
        ns = a.seeds if a.seeds is not None else (5 if a.world == "playground" else 4)
        run(a.world, ns, a.rounds, os.path.join(a.out, f"probe_{a.world}.json"))
    print("table:", write_tex(a.out))


if __name__ == "__main__":
    main()
