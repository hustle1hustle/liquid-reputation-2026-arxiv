"""Shared helpers for the tasks in tasks/: the tier ladder, the circularity knobs, CIs, output.

Everything here runs on the SYNTHETIC graph (rep-synth). Status: synthetic, untested on real data.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import TIER_COLS, synthetic_meta

# ---------------------------------------------------------------- tier ladder
# One ladder for travel and AI spend, from meta.json "ladders" (cents / 100). Tier t has the
# provable floor LADDER[t]. Tier 1 has a provable floor of $0 (any attested non-zero spend), so
# for spend accounting it carries a stylised price of $50 ("one real account with one real
# payment"). That $50 is a modelling choice, not a measured cost.
T1_STYLISED_SPEND_USD = 50


def ladder_usd(context: str = "travel") -> dict[int, int]:
    floors = synthetic_meta()["ladders"][context]["floors"]
    return {0: 0, **{t: int(f) // 100 for t, f in enumerate(floors, start=1)}}


def spend_floor_usd(tier: int, context: str = "travel") -> int:
    """Lower bound on outlay to hold one claim at `tier`: the tier floor, or the stylised t1 price.

    Lower bound on outlay, not net cost; value consumed and resale are not subtracted.
    """
    if tier <= 0:
        return 0
    return T1_STYLISED_SPEND_USD if tier == 1 else ladder_usd(context)[tier]


# ---------------------------------------------------------------- circularity knobs
def tier_max(nodes: pd.DataFrame) -> dict[str, int]:
    return {c: int(nodes[c].max()) for c in TIER_COLS}


def noisy_tiers(nodes: pd.DataFrame, sigma: float, rng: np.random.Generator) -> pd.DataFrame:
    """Attested signal as a noisy proxy: tier = clip(round(tier_gen + N(0, sigma^2)), 0, max).

    sigma = 0 returns the generator's tiers, which are drawn from the latent
    archetype (the oracle setting, circular by construction).
    """
    out = nodes[TIER_COLS].copy()
    if sigma <= 0:
        return out
    mx = tier_max(nodes)
    for c in TIER_COLS:
        out[c] = np.clip(np.rint(nodes[c].to_numpy() + rng.normal(0, sigma, len(nodes))), 0, mx[c]).astype(int)
    return out


def declared_tiers(nodes: pd.DataFrame, sigma: float, rho: float, rng: np.random.Generator,
                   newcomer: np.ndarray | None = None, newcomer_skew: float = 1.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Self-declared signal: an independent noisy proxy at the same sigma, then misreporting.

    A fraction rho of users inflate every declared tier to the maximum. Misreporters are drawn
    uniformly by default. With newcomer_skew = s > 1 (and a boolean newcomer mask), a newcomer is
    s times as likely as an established user to misreport, holding the overall rate at rho.
    Returns (declared tiers, misreporter mask).
    """
    out = noisy_tiers(nodes, sigma, rng)
    n = len(nodes)
    k = int(round(rho * n))
    if k == 0:
        return out, np.zeros(n, bool)
    w = np.ones(n)
    if newcomer is not None and newcomer_skew != 1.0:
        w = np.where(newcomer, newcomer_skew, 1.0)
    liars = np.zeros(n, bool)
    liars[rng.choice(n, size=k, replace=False, p=w / w.sum())] = True
    mx = tier_max(nodes)
    for c in TIER_COLS:
        col = out[c].to_numpy().copy()
        col[liars] = mx[c]
        out[c] = col
    return out, liars


# ---------------------------------------------------------------- stats
def ci95(values) -> dict:
    """Mean and 95% t-interval over seeds."""
    from scipy import stats

    v = np.asarray(values, float)
    m = float(v.mean())
    if len(v) < 2 or v.std(ddof=1) == 0:
        return {"mean": round(m, 4), "lo": round(m, 4), "hi": round(m, 4), "n": int(len(v))}
    h = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
    return {"mean": round(m, 4), "lo": round(m - h, 4), "hi": round(m + h, 4), "n": int(len(v))}


def quantiles(values) -> dict:
    """Median and IQR; +inf (never reached) is kept and serialised as null."""
    v = np.sort(np.asarray(values, float))
    q = np.quantile(v, [0.25, 0.5, 0.75], method="lower") if len(v) else [np.nan] * 3
    f = lambda x: None if not np.isfinite(x) else round(float(x), 2)
    return {"q25": f(q[0]), "median": f(q[1]), "q75": f(q[2]),
            "share_reached": round(float(np.isfinite(v).mean()), 4), "n": int(len(v))}


def save_results(task_dir: Path, results: dict) -> None:
    results = {"label": "SYNTHETIC; harness check, untested on real data",
               "dataset": f"rep-synth v{synthetic_meta()['version']}", **results}
    (Path(task_dir) / "results.json").write_text(json.dumps(results, indent=2) + "\n")
