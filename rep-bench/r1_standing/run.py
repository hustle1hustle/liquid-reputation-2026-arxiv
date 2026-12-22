"""R1 on standing itself (PROTOCOL.md, amendment of 24 November 2026, later; the paper's R1-on-standing table). SIMULATION SEEDED BY REAL DATA
(forest) and SYNTHETIC (playground). Registers one mechanism here, leaves the release package unchanged.

    python -I run.py playground|forest [--data-dir PATH]      (threads pinned to 1; NPROC env, default 2)
Writes out_<kind>/ (per-seed files, reused), results_<kind>.json. Aggregates only."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [PKG, os.path.join(PKG, "plugin"), os.path.join(PKG, "core")]
import numpy as np
from plugin import register
from plugin import bench
from plugin.mechanisms import _Standing, ppr


def gated_mass(view, w, tau):
    g = np.array(view.facts) * ((np.asarray(view.facts) >= tau - 1e-9) & np.asarray(view.principal))
    d = view.delegation
    m = g.copy()
    if len(d.node):
        f = g[d.owner] * w ** d.generation * d.count * d.share
        m = m + np.bincount(d.node, weights=f, minlength=view.n)
    return m


@register("conserved_seed2", label="standing, conserved, seeds: mass >= 2", params=dict(tau=2.0))
class ConservedSeed2(_Standing):
    rule = "b"

    def __init__(self, w=0.5, tau=2.0):
        super().__init__(w); self.tau = tau

    def _Q(self, view):
        return (gated_mass(view, self.w, self.tau) * view.present)[:, None] * view.claims

    def score(self, view, intent):
        q = gated_mass(view, self.w, self.tau) * view.present * view.claims[:, intent]
        r0 = self._col.get(intent)
        if r0 is None and self._r is not None:
            r0 = self._r[:, intent]
        self._col[intent] = ppr(self.g.get(view), q, r0=r0, tol=1e-6, maxit=150)
        return self._col[intent]

CAPT = {}
_orig = bench.pick_min


def _capture(parts, idx):
    keys = list(parts)
    hub = {v for _, v in bench.GOALS["hub"]}
    if keys and isinstance(keys[0], tuple) and all(k[0] in hub for k in keys):
        CAPT.setdefault("calls", []).append({k: (np.asarray(parts[k][0], float), np.asarray(parts[k][1], float)) for k in keys})
    return _orig(parts, idx)


bench.pick_min = _capture


def hub_parts(name, res):
    """Per-seed (cost, expected frauds) for the hub goals at tau = 2, as the scorecard pools them."""
    CAPT.clear()
    row = bench.summarize(res, name)
    # the goal loop calls pick_min once per tau in REF_TAU order (0, 2, 10); take the tau = 2 call
    calls = CAPT.get("calls", [])
    return row, calls[bench.REF_TAU.index(2)] if len(calls) >= 3 else None


if __name__ == "__main__":
    kind = sys.argv[1]
    nproc = int(os.environ.get("NPROC", 2)); seeds = list(range(int(os.environ.get("R1_SEEDS", 20))))
    tag = os.environ.get("R1_TAG", ""); out_dir = os.path.join(HERE, f"out_{kind}{tag}")
    res = {}
    for name in ("conserved", "conserved_seed2"):
        res[name] = bench.run_jobs([(kind, name, sd, ("b1", "b2", "b3"), 200, out_dir) for sd in seeds], nproc)
    rows, parts = {}, {}
    for name in res:
        rows[name], parts[name] = hub_parts(name, res[name])
    idx = bench.boot_idx(len(seeds))
    B = {n: np.stack([bench._boot_ratio(c, e, idx) for (c, e) in parts[n].values()]).min(0) for n in parts}
    ratio = B["conserved_seed2"] / B["conserved"]
    ok = np.isfinite(ratio)
    out = dict(kind=kind, label=rows["conserved"]["data_label"], seeds=seeds,
               paired_ratio_tau2=dict(boot_median=float(np.median(ratio[ok])), lo=float(np.percentile(ratio[ok], 2.5)),
                                      hi=float(np.percentile(ratio[ok], 97.5)), finite_share=float(ok.mean())),
               headline={n: {k: v for k, v in bench.headline(rows[n]).items()} for n in rows})
    json.dump(out, open(os.path.join(HERE, f"results_{kind}{tag}.json"), "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
