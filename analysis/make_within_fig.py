"""Regenerate report/figs/within_dataset_results.png from the committed result CSVs.

The TF-IDF + LR bars are the deterministic single-run test scores printed by
01_daicwoz.ipynb and 02_eatd.ipynb (no seed variance, hence no error bars).

Run from the repository root:  uv run analysis/make_within_fig.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODELS = ["TF-IDF\n+ LR", "BERT\nBase", "BERT\nWindow", "RoBERTa\nBase", "RoBERTa\nWindow"]
KEYS = ["BERT-base", "BERT-window", "RoBERTa-base", "RoBERTa-window"]
# macro_f1, auroc from the TF-IDF cells of 01_daicwoz.ipynb / 02_eatd.ipynb
TFIDF = {"EATD": (0.547, 0.673), "DAIC-WOZ": (0.646, 0.742)}
TITLES = {"EATD": "EATD (test: 33 participants, 6 depressed)",
          "DAIC-WOZ": "DAIC-WOZ (test: 47 participants, 14 depressed)"}
CSVS = {"EATD": "eatd_multiseed_runs.csv", "DAIC-WOZ": "daicwoz_multiseed_runs.csv"}

fig, axes = plt.subplots(1, 2, figsize=(12, 4.83), sharey=True)
for ax, name in zip(axes, ["EATD", "DAIC-WOZ"]):
    g = pd.read_csv(CSVS[name]).groupby("model", sort=False)[["macro_f1", "auroc"]].agg(["mean", "std"])
    macro = [TFIDF[name][0]] + [g.loc[k, ("macro_f1", "mean")] for k in KEYS]
    macro_err = [0] + [g.loc[k, ("macro_f1", "std")] for k in KEYS]
    auroc = [TFIDF[name][1]] + [g.loc[k, ("auroc", "mean")] for k in KEYS]
    auroc_err = [0] + [g.loc[k, ("auroc", "std")] for k in KEYS]

    x = np.arange(len(MODELS))
    w = 0.38
    ax.bar(x - w / 2, macro, w, yerr=macro_err, capsize=4, label="Macro-F1", color="#4C78A8")
    ax.bar(x + w / 2, auroc, w, yerr=auroc_err, capsize=4, label="AUROC", color="#F58518")
    ax.axhline(0.5, ls="--", c="gray", lw=1)
    ax.set_xticks(x, MODELS)
    ax.set_ylim(0, 1.02)
    ax.set_title(TITLES[name])
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Test score (mean ± std, 5 seeds)")
axes[0].legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig("report/figs/within_dataset_results.png", dpi=120)
print("wrote report/figs/within_dataset_results.png")
