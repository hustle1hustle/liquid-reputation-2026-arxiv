"""Replot Q3 from stored aggregate coordinates.
Adapted from REP Bench core/analyze_q3_strict.py (Apache-2.0).
Changes include summary input and standalone four-panel output."""
import argparse
import json
from pathlib import Path

NAME = {"standing": "standing only", "eps05_paid": "eps 0.05 paid-gated", "thompson": "Thompson (optimistic prior)",
        "ucb": "UCB", "reserve10": "reserved slot 10%", "spectral_ucb": "SpectralUCB (k = 50)",
        "spectral_ts": "spectral Thompson (k = 50)", "oracle_cap": "capacity-capped oracle"}
COL = {"standing": "#222222", "eps05_paid": "#9a9a9a", "thompson": "#c0392b", "ucb": "#e67e22",
       "reserve10": "#27a35a", "spectral_ucb": "#2c6fbb", "spectral_ts": "#8e44ad", "oracle_cap": "#555555"}


def draw(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcdefaults()
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    meta = {"Creator": None, "Producer": None, "CreationDate": None}
    titles = {"forest": "Forest (simulation seeded by real data)", "playground": "Synthetic graph"}
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.4), gridspec_kw=dict(height_ratios=[1.4, 1]))
    fig.subplots_adjust(wspace=0.25, hspace=0.42)
    for j, kind in enumerate(titles):
        ax = axs[0, j]
        for i, pol in enumerate(NAME):
            y = data[kind][pol]["share"]
            if pol == "oracle_cap":
                ax.axhline(y[0], color=COL[pol], ls="--", lw=1, label=NAME[pol] + " (f-independent)")
                continue
            x = np.array([0.1, 1.0]) * (1 + (i - 3) * 0.008)
            ax.plot(x, y, marker="o", ms=3.5, lw=1.2, color=COL[pol], label=NAME[pol])
        ax.set_xscale("log")
        ax.set_xticks([0.1, 1.0])
        ax.set_xticklabels(["0.1", "1"])
        ax.minorticks_off()
        ax.set_ylim(-0.04, 1.04)
        ax.set_xlabel(r"incumbent history scale $\psi$")
        ax.set_title(f"{'AB'[j]}. {titles[kind]}")
        ax.set_ylabel("share of seeds: best newcomer\nin top 20 by round 200")
        ax = axs[1, j]
        for pol in NAME:
            if pol == "oracle_cap":
                continue
            c = data[kind][pol]["curve"]
            x = np.arange(1, 201)
            mm, lo, hi = (np.array(c[k]) / 1e3 for k in ("mean", "lo", "hi"))
            ax.plot(x, mm, color=COL[pol], lw=1.1)
            ax.fill_between(x, lo, hi, color=COL[pol], alpha=0.18, lw=0)
        ax.set_xlabel(r"round after newcomer entry ($\psi = 1$, newcomers stay fresh)")
        ax.set_ylabel("cumulative regret vs capped\noracle (thousand exp. successes)")
        label = "simulation seeded by real data" if kind == "forest" else "synthetic graph"
        ax.set_title(f"{'CD'[j]}. Regret, {label}")
        ax.set_xlim(0, 200)
        ax.set_ylim(bottom=0)
    axs[0, 1].legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(output, format="pdf", bbox_inches="tight", metadata=meta)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("q3_redesign.pdf"))
    output = parser.parse_args().output
    data = json.loads(Path(__file__).with_name("q3.json").read_text())
    draw(data, output)


if __name__ == "__main__":
    main()
