"""Q3 figure: newcomer precision@50 for ai_power against tier noise sigma (SYNTHETIC).

Reads tasks/cold_start/results.json (run tasks/cold_start/baseline.py first). Lines: attested,
self-declared and base rate, mean and 95% interval over seeds, at the default misreporting rate.
The attested signal at sigma = 0 uses the generator tiers; relevance has an independent component,
so it is drawn as a dashed reference, not an oracle.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "tasks" / "cold_start" / "results.json"
KEY = "newcomers/ai_power"


def main(out_stem: str = "q3_newcomers"):
    r = json.loads(RES.read_text())
    sig, rho = r["setup"]["sigmas"], r["setup"]["default"]["rho"]
    grid = r["grid"]
    fig, ax = plt.subplots(figsize=(16, 6), dpi=100)
    fig.patch.set_facecolor("white")
    series = [("verified", "attested tiers", "#3B5BFF"), ("declared", "self-declared tiers", "#e8710a")]
    for key, label, color in series:
        xs = [s for s in sig if not (key == "verified" and s == 0)]
        ys = [grid[f"sigma={s},rho={rho}"][KEY][f"{key}_p@50"] for s in xs]
        ax.fill_between(xs, [y["lo"] for y in ys], [y["hi"] for y in ys], color=color, alpha=0.15, lw=0)
        ax.plot(xs, [y["mean"] for y in ys], "o-", color=color, lw=2.6, ms=7)
        ax.text(xs[-1] + 0.04, ys[-1]["mean"], label, va="center", fontsize=14, color=color, fontweight="bold")
    base = [grid[f"sigma={s},rho={rho}"][KEY]["base_rate"]["mean"] for s in sig]
    ax.plot(sig, base, color="#5f6368", lw=1.5, ls=":")
    ax.text(sig[-1] + 0.04, base[-1], "base rate (random)", va="center", fontsize=13, color="#5f6368")
    oracle = grid[f"sigma=0.0,rho=0.0"][KEY]["verified_p@50"]["mean"]
    ax.axhline(oracle, color="#3B5BFF", lw=1, ls="--")
    ax.text(sig[-1] + 0.04, oracle - 0.025, "sigma = 0: generator tiers", va="top", fontsize=12, color="#3B5BFF")
    ax.set_xlim(-0.08, sig[-1] + 0.75)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(sig, [str(s) for s in sig], fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xlabel("sigma, noise on the attested tiers", fontsize=13)
    ax.set_ylabel("precision@50 among newcomers", fontsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    n = r["setup"]["seeds"]
    ax.text(0.0, 1.02, f"intent ai_power, newest 10% of accounts, {int(rho * 100)}% of accounts inflate declared tiers; "
            f"mean and 95% interval over {n} seeds", transform=ax.transAxes, fontsize=11, color="#5f6368")
    ax.text(0.995, 0.02, "SYNTHETIC", transform=ax.transAxes, ha="right", va="bottom", fontsize=11,
            color="#5f6368", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9aa0a6"))
    fig.tight_layout()
    fig.savefig(REPO / "figures" / f"{out_stem}.png", dpi=100, facecolor="white")
    fig.savefig(REPO / "figures" / f"{out_stem}.pdf", facecolor="white", metadata={"CreationDate": None})
    print(f"wrote figures/{out_stem}.png, figures/{out_stem}.pdf")


if __name__ == "__main__":
    main()
