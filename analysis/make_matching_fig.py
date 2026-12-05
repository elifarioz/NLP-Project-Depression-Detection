"""Regenerate report/figs/matching_results.png from the CSVs written by 07_length_topic_matching.ipynb.

Dots are mean test AUROC per DAIC-WOZ input condition. Whiskers: participant-bootstrap 95% CI for the
deterministic TF-IDF runs, +/- std over 5 runs otherwise (TF-IDF condition B: 5 excerpt seeds;
RoBERTa: 5 training seeds).

Run from the repository root:  uv run analysis/make_matching_fig.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CONDITIONS = ["A. Full transcript", "B. Random excerpt", "C. Topic-matched",
              "D. 100-word excerpts", "E. Topic-matched 100-word excerpts"]
DIRS = ["Within DAIC-WOZ", "DAIC-WOZ → EATD", "EATD → DAIC-WOZ"]
STYLE = {"TF-IDF + LR": dict(color="#257de0", marker="o", off=0.14),
         "RoBERTa": dict(color="#f47230", marker="s", off=-0.14)}

runs = pd.concat([pd.read_csv("matching_tfidf_runs.csv"), pd.read_csv("matching_transformer_runs.csv")],
                 ignore_index=True)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
y = np.arange(len(CONDITIONS))[::-1]
for ax, d in zip(axes, DIRS):
    for model, st in STYLE.items():
        g = runs[(runs["model"] == model) & (runs["direction"] == d)]
        mean, lo, hi = [], [], []
        for c in CONDITIONS:
            r = g[g["condition"] == c]
            m = r["auroc"].mean()
            if len(r) == 1 and "auroc_lo" in r and pd.notna(r["auroc_lo"].iloc[0]):
                l, h = r["auroc_lo"].iloc[0], r["auroc_hi"].iloc[0]
            else:
                l, h = m - r["auroc"].std(), m + r["auroc"].std()
            mean.append(m); lo.append(m - l); hi.append(h - m)
        ax.errorbar(mean, y + st["off"], xerr=[lo, hi], fmt=st["marker"], ms=7, lw=2, capsize=0,
                    color=st["color"], label=model)
    ax.axvline(0.5, ls="--", c="#9c9c9c", lw=1)
    ax.set_xlim(0.2, 1.0)
    ax.set_title(d, fontsize=11)
    ax.set_xlabel("Test AUROC")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(y, CONDITIONS)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
fig.text(0.5, -0.03, "Whiskers: TF-IDF, participant-bootstrap 95% CI (condition B: ± std over 5 excerpt seeds); "
         "RoBERTa, ± std over 5 seeds. Dashed line: chance (AUROC 0.5).",
         ha="center", fontsize=8.5, color="#555555")
fig.tight_layout()
fig.savefig("report/figs/matching_results.png", dpi=150, bbox_inches="tight")
print("wrote report/figs/matching_results.png")
