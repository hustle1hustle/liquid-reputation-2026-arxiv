"""Diagnostic for the q3_strict spectral basis: eigenvalues of the k = 50 basis, connected components of the agent
graph at entry, and how concentrated each eigenvector is on one component. Aggregates only, no ids.
Usage: python -I -B spectral_diag.py [seeds, default 0,1]"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "core")))
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import q3_strict as Q
import q3_exposure as qx
from common import K


def entry(kind, seed):
    Wd = qx.forest_world(seed, qx.lam()) if kind == "forest" else qx.playground_world(seed)
    Wd = dict(Wd); Wd["Q"] = Q.S_SCALE * np.asarray(Wd["Q"], float)
    s = Q.StrictSim(Wd, "spectral_ucb", Q.CAP[kind], np.inf, rule="b", w=0.5, seed=seed, n_new=10, n_att=0, p_det=0.0, tau=3)
    k = int(np.random.default_rng(800 + seed).integers(K)); s.k_new = k
    for t in range(Q.T0):
        s.step()
    el = np.nonzero(s.provider & s.active & s.claims[:, k])[0]
    bv = s.Q[el] * s.skill[el, k]; s.q_new = min(Q.Q_CAP, bv.max() + 0.05)
    new = s.add_newcomers(10, k, Q=s.q_new, mass=1.2, arch=s.A_new)
    s.arch[new] = s.A_new; s.is_new[new] = True
    return s, k, el, new


def main():
    seeds = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0,1").split(",")]
    out = []
    for kind in ("forest", "playground"):
        for seed in seeds:
            t0 = time.time()
            s, k, el, new = entry(kind, seed)
            s.build_spectral(seed)
            src = np.concatenate(s.s_src + [s.ekeys // s.T]); dst = np.concatenate(s.s_dst + [s.ekeys % s.T])
            m = s.active[src] & s.active[dst] & (src != dst)
            A = sp.coo_matrix((np.ones(m.sum()), (src[m], dst[m])), shape=(s.T, s.T)).tocsr()
            act = np.nonzero(s.active)[0]
            Aa = A[act][:, act]
            ncomp, lab = connected_components(Aa, directed=False)
            sizes = np.bincount(lab)
            U = s.U[act]
            # share of each eigenvector's squared mass on its largest component
            conc = []
            for j in range(U.shape[1]):
                e = np.bincount(lab, weights=U[:, j] ** 2)
                conc.append(float(e.max() / max(e.sum(), 1e-300)))
            conc = np.array(conc)
            big = np.argmax(sizes)
            giant_share_basis = float(np.mean([np.bincount(lab, weights=U[:, j] ** 2).argmax() == big for j in range(U.shape[1])]))
            lam = s.lamL
            labT = -np.ones(s.T, int); labT[act] = lab
            out.append(dict(kind=kind, seed=seed, n_active=int(len(act)), n_components=int(ncomp),
                            giant_component_size=int(sizes.max()), n_singletons=int((sizes == 1).sum()),
                            share_eligible_in_giant=float(np.mean(labT[el] == big)),
                            newcomers_in_giant=int(np.sum(labT[new] == big)),
                            eig_laplacian=[float(x) for x in lam],
                            n_eig_below_1e_6=int((lam < 1e-6).sum()), n_eig_below_1e_3=int((lam < 1e-3).sum()),
                            n_eig_below_1e_2=int((lam < 1e-2).sum()),
                            basis_conc_on_one_component_median=float(np.median(conc)),
                            n_basis_vectors_conc_gt_099=int((conc > 0.99).sum()),
                            share_basis_vectors_mainly_on_giant=giant_share_basis,
                            newcomer_norm_median=float(np.median(np.linalg.norm(s.U[new], axis=1))),
                            eligible_norm_median=float(np.median(np.linalg.norm(s.U[el], axis=1))),
                            share_eligible_zero_feature=float(np.mean(np.linalg.norm(s.U[el], axis=1) < 1e-8)),
                            seconds=round(time.time() - t0, 1)))
            r = out[-1]
            print(kind, seed, {kk: v for kk, v in r.items() if kk != "eig_laplacian"}, "eig[:5,-3:]", np.round(lam[:5], 6), np.round(lam[-3:], 4), flush=True)
    with open(os.path.join(HERE, "out", "q3_spectral_diag.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
