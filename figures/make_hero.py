"""Hero figure: does the attested profile predict who invites after week T? (REP Web, REAL-DERIVED.)

Reads tasks/real_fanout/results.json (run tasks/real_fanout/baseline.py with --att on the REP Web
files first; the files are not in this repo, the results file is). For each cut-off week, test AUC
and average precision of the nested logistic models (activity; + engagement; + attested profile)
and of two graph scorers, with 95% corrected resampled t intervals over 10 splits. Population: users
whose awards are dated, so every feature is as of T. Aggregates only.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "tasks" / "real_fanout" / "results.json"
SERIES = [
    ("out_degree", "invites so far", "#9aa0a6"),
    ("deepwalk_netmf", "DeepWalk/NetMF + activity", "#5f6368"),
    ("activity|logreg", "activity", "#e8710a"),
    ("activity+engagement|logreg", "activity + engagement", "#7b3fbf"),
    ("activity+engagement+att|logreg", "activity + engagement + attested profile", "#3B5BFF"),
]


def main(out_stem: str = "hero"):
    r = json.loads(RES.read_text())
    cuts = list(r["cutoffs"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), dpi=100)
    fig.patch.set_facecolor("white")
    width = 0.8 / len(SERIES)
    for ax, met, title in [(axes[0], "auc", "test AUC"), (axes[1], "ap", "average precision")]:
        for j, (key, label, color) in enumerate(SERIES):
            for i, T in enumerate(cuts):
                m = r["cutoffs"][T]["scorers"][key][met]
                x = i + (j - (len(SERIES) - 1) / 2) * width
                ax.plot([x, x], [m["lo"], m["hi"]], color=color, lw=2, solid_capstyle="round")
                ax.plot(x, m["mean"], "o", color=color, ms=7, mec="white", mew=1.2,
                        label=label if i == 0 else None)
        if met == "ap":
            for i, T in enumerate(cuts):
                b = r["cutoffs"][T]["setup"]["base_rate"]
                ax.plot([i - 0.42, i + 0.42], [b, b], color="#5f6368", lw=1, ls=":")
            ax.text(len(cuts) - 0.5, r["cutoffs"][cuts[-1]]["setup"]["base_rate"], " base rate",
                    va="center", fontsize=11, color="#5f6368")
        labels = [f"{T}\n{r['cutoffs'][T]['setup']['evaluated_users']:,} users, "
                  f"{r['cutoffs'][T]['setup']['positives']} positives" for T in cuts]
        ax.set_xticks(range(len(cuts)), labels, fontsize=11)
        ax.set_ylabel(title, fontsize=13)
        ax.set_ylim(0.4 if met == "auc" else 0, 1.0 if met == "auc" else 0.4)
        ax.grid(axis="y", color="#e8eaed", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(loc="lower left", fontsize=11, frameon=False)
    fig.suptitle("REP Web, real users (pseudonymized): who invites someone after cut-off week T. "
                 "The attested profile adds nothing measurable over activity and engagement.",
                 fontsize=13, x=0.01, ha="left", color="#202124")
    fig.text(0.01, 0.01, "Users whose awards are dated (Telegram-linked), so every feature is as of T. "
             "Nested logistic models; 95% corrected resampled t intervals over 10 splits (Nadeau and Bengio, 2003).",
             fontsize=10.5, color="#5f6368")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(REPO / "figures" / f"{out_stem}.png", dpi=100, facecolor="white")
    fig.savefig(REPO / "figures" / f"{out_stem}.pdf", facecolor="white", metadata={"CreationDate": None})
    print(f"wrote figures/{out_stem}.png, figures/{out_stem}.pdf")


if __name__ == "__main__":
    main()
