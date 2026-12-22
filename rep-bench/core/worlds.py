"""Seed worlds for the ABM.

forest_world: simulation seeded by real data (REP Web invite forest + real node signals).
playground_world: SYNTHETIC (the generator export in data/synthetic/graph_export.public.json, read-only;
one of its 10,000 accounts is set by hand, see DATASHEET.md).
"""
import json
import numpy as np
from scipy.stats import norm
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *


PLAYGROUND = "graph_export.public.json"   # file name inside data/synthetic/ of this package
_F = None


def forest():
    global _F
    if _F is None:
        _F = load_forest()
    return _F


def forest_world(seed, lam):
    F = forest(); rng = np.random.default_rng(1000 + seed)
    a = F["attrs"]; N = F["N"]
    fees = impute_fees(F, rng)
    Y = sample_latent_given_fees(F, fees, lam, rng, sweeps=30)
    Q = quality_from_latent(Y)
    nb = F["branch"].max() + 1
    centers = rng.dirichlet(0.3 * np.ones(K), size=nb)
    theta = tastes_for(F["branch"], centers, rng)
    claims, skill = claims_skill(theta)
    mass = (np.vectorize(PAY_MASS.get)(fees) + np.vectorize(ONCHAIN_MASS.get)(a.att_onchain.values)
            + np.vectorize(SOCIAL_MASS.get)(a.att_social.values))
    hist = np.vectorize(HIST_FROM_FACTS.get)(a.facts.values)
    src = np.r_[F["child"], F["parent"]]; dst = np.r_[F["parent"], F["child"]]
    return dict(kind="forest", label="simulation seeded by real data", N=N, mass=mass.astype(float),
                theta=theta, claims=claims, skill=skill, Q=Q, arch=np.zeros(N, int), fit=np.ones((1, 1)),
                src=src, dst=dst, wt=np.ones(len(src)), hist=hist.astype(int),
                fan=F["fan"], depth=F["depth"], profile=None, paid=np.isin(fees, ["lt_100", "gte_100"]),
                Y=Y, R=3000)


# ---------------- playground (SYNTHETIC) ----------------
# Archetype parameters transcribed from the generator source: presence probabilities of the
# 4 sealed spend contexts, presence of the 7 unsealed bands, taste centroid.
ARCH_W = [0.10, 0.12, 0.12, 0.15, 0.08, 0.13, 0.30]
ARCH_CTX_P = np.array([[0.9, 0.95, 0.7, 0.25], [0.55, 0.95, 0.5, 0.5], [0.95, 0.6, 0.85, 0.15],
                       [0.35, 0.4, 0.4, 0.8], [0.95, 0.6, 0.6, 0.1], [0.25, 0.5, 0.4, 0.55],
                       [0.35, 0.3, 0.45, 0.35]])
ARCH_EXTRA_P = np.array([[0.4, 0.6, 0.3, 0.2, 0.2, 0.8, 0.8], [0.95, 0.85, 0.4, 0.35, 0.3, 0.5, 0.6],
                         [0.3, 0.5, 0.6, 0.15, 0.5, 0.5, 0.85], [0.3, 0.3, 0.5, 0.4, 0.3, 0.4, 0.5],
                         [0.2, 0.5, 0.3, 0.2, 0.2, 0.9, 0.7], [0.5, 0.3, 0.45, 0.7, 0.85, 0.35, 0.4],
                         [0.15, 0.35, 0.4, 0.15, 0.3, 0.6, 0.45]])
ARCH_TASTE = np.array([[8, 8, 4, 7, 3, 6, 6, 3], [7, 6, 3, 8, 2, 6, 4, 3], [8, 5, 3, 5, 3, 4, 7, 4],
                       [7, 8, 7, 7, 5, 7, 7, 5], [4, 3, 2, 4, 7, 5, 4, 8], [5, 4, 8, 6, 4, 5, 4, 7],
                       [3, 2, 3, 4, 3, 5, 3, 8]], float)


def arch_fit():
    """True archetype-to-archetype match quality: cosine of standardized archetype profiles
    (context presence, band presence, taste centroid), rescaled to [0.15, 1]."""
    P = np.c_[ARCH_CTX_P, ARCH_EXTRA_P, ARCH_TASTE / 9]
    P = (P - P.mean(0)) / (P.std(0) + 1e-9)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    C = P @ P.T
    return 0.15 + 0.85 * (C - C.min()) / (C.max() - C.min())


_PG = None


def playground_raw():
    global _PG
    if _PG is None:
        # the export the paper's synthetic-world tables were run on, public part (DATASHEET.md).
        # Only meta.n, users and reps are read (plus ladders and extra_names, carried along).
        with open(datapaths.synthetic_file(PLAYGROUND)) as f:
            d = json.load(f)
        u = d["users"]
        n = d["meta"]["n"]
        ctx = np.c_[[u[k] for k in ["travelT", "aiT", "mobT", "gamT"]]].T.astype(int)
        bands = np.c_[[u[k] for k in d["extra_names"]]].T.astype(int)
        taste = np.c_[[u[f"t{k}"] for k in range(8)]].T.astype(float)
        inv = np.array(u["invite"]); arch = np.array(u["arch"])
        reps = np.array(d["reps"], int)
        ladders = d["ladders"]
        _PG = dict(n=n, ctx=ctx, bands=bands, taste=taste, inv=inv, arch=arch, reps=reps,
                   ladders=ladders, band_names=d["extra_names"])
    return _PG


def playground_world(seed, mass_mode="joint"):
    """mass_mode: 'joint' (sealed tiers + bands, breadth-weighted) or 'spend' (single linear $ spend)."""
    G = playground_raw(); rng = np.random.default_rng(2000 + seed)
    n = G["n"]
    child = np.nonzero(G["inv"] >= 0)[0]; parent = G["inv"][child]
    fan = np.bincount(parent, minlength=n)
    depth = np.zeros(n, int)
    for i in range(n):
        if G["inv"][i] >= 0:
            depth[i] = depth[G["inv"][i]] + 1
    theta = G["taste"] + 0.5
    theta = theta ** 3; theta /= theta.sum(1, keepdims=True)
    claims = G["taste"] >= 7
    claims[np.arange(n), G["taste"].argmax(1)] = True
    skill = np.ones((n, K))
    Q = rng.beta(5, 2, size=n)                     # SYNTHETIC individual reliability, independent
    mass = playground_mass(G["ctx"], G["bands"], mass_mode)
    e = G["reps"]
    src = np.r_[child, parent, e[:, 0]]; dst = np.r_[parent, child, e[:, 1]]
    hist = np.bincount(e[:, 1], minlength=n)
    prof = np.c_[G["ctx"] / 4, G["bands"] / 4, G["taste"] / 9]
    prof = (prof - prof.mean(0)) / (prof.std(0) + 1e-9)
    prof /= np.linalg.norm(prof, axis=1, keepdims=True)
    return dict(kind="playground", label="SYNTHETIC", N=n, mass=mass, theta=theta, claims=claims,
                skill=skill, Q=Q, arch=G["arch"].copy(), fit=arch_fit(), src=src, dst=dst,
                wt=np.ones(len(src)), hist=hist, fan=fan, depth=depth, profile=prof, R=1000,
                ctx=G["ctx"], bands=G["bands"])


# price units (stated in MODEL.md): sealed spend contexts priced at their tier floor in USD;
# travel and AI ladders are in cents (floors 0, 1k, 5k, 25k, 100k USD); mobility in trips
# priced at 15 USD per trip, gaming in hours priced at 1 USD per hour (synthetic unit prices).
CTX_FLOOR_USD = np.array([[0, 1000, 5000, 25000, 100000], [0, 1000, 5000, 25000, 100000],
                          [0, 50 * 15, 500 * 15, 2000 * 15, 2000 * 15],
                          [0, 100, 1000, 5000, 5000]], float)


def spend_usd(ctx):
    return sum(CTX_FLOOR_USD[c][ctx[:, c]] for c in range(4))


def playground_mass(ctx, bands, mode):
    if mode == "spend":
        return spend_usd(ctx) / 1000.0            # linear, 1 mass per 1,000 USD
    # joint: geometric-mean breadth score over 11 platforms (4 sealed tiers + 7 bands, levels 0-4)
    L = np.c_[ctx, bands].astype(float)
    return np.expm1(np.log1p(L).mean(1))
