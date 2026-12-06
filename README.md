# Comparing Linguistic Characteristics and Cross-Dataset Generalization for Depression Detection

CS 584 course project. We compare the linguistic characteristics of two depression-detection
corpora — **DAIC-WOZ** (English clinical interviews) and **EATD** (Chinese, used here in its
English machine translation) — and study how their differences affect depression-detection
models under within-dataset, cross-dataset and combined-dataset evaluation.

Models: tuned TF-IDF + logistic regression baseline and fine-tuned BERT / RoBERTa, each with
two input strategies for long transcripts (Base = first 510 tokens, Window = overlapping
510-token chunks averaged). All transformer results are averaged over 5 seeds. The full write-up
is in `report/`.

Team: Elif Arioz, Jiazhou (Jojo) Wang, ChienHua (Liam) Li, Jou Chun (Selina) Lai.

## Setup

```bash
uv sync                 # creates .venv with pinned versions from uv.lock
uv run jupyter lab      # or: uv run jupyter nbconvert --to notebook --execute <nb>
```

A CUDA GPU is strongly recommended for the transformer notebooks (they run on CPU, slowly).
The first transformer cell pins deterministic GPU kernels, so reruns on the same hardware and
package versions give identical numbers; across GPU models compare mean ± std over seeds.

## Data

| Dataset | Source | What is committed |
|---|---|---|
| DAIC-WOZ (AVEC 2017) | Request access from the AVEC organizers; **redistribution is not allowed** | Official split files (`*_split_Depression_AVEC2017.csv`, `full_test_split.csv`) and participant transcripts in `all_csv_nlp/` (extracted from the raw release with `extract_transcripts.py`) |
| EATD | [IDAIC repository](https://github.com/LEAF-Lab-Stevens/IDAIC) | `mentalHealth_bt.json` (answers; the `*_12` keys are the M2M-100 1.2B English translation used in the experiments) and `data/eatd_sds_scores.csv` (SDS scores extracted from IDAIC's `label_files_EATD/*.txt`) |

Processed, model-ready tables are committed so the modeling notebooks run without repeating
data preparation: `data/daicwoz.csv` (189 participants, official split) and `data/eatd.csv`
(162 participants, own stratified 60/20/20 split, seed 42).

## Notebooks (run in this order)

| # | Notebook | Inputs | Outputs |
|---|---|---|---|
| 1 | `01_daicwoz.ipynb` | AVEC split files, `all_csv_nlp/` | `data/daicwoz.csv`, TF-IDF test metrics |
| 2 | `01_daicwoz_bert.ipynb` | `data/daicwoz.csv` | `daicwoz_transformer_results.csv` (LR search), `daicwoz_multiseed_runs.csv` (5 seeds) |
| 3 | `02_eatd.ipynb` | `mentalHealth_bt.json`, `data/eatd_sds_scores.csv` | `data/eatd.csv`, `eatd_transformer_results.csv`, `eatd_multiseed_runs.csv` |
| 4 | `03_cross_dataset.ipynb` | both `data/*.csv`, both `*_transformer_results.csv` (for the selected learning rates) | `cross_tfidf_results.csv`, `cross_transformer_runs.csv` |
| 5 | `04_linguistic_analysis.ipynb` (Task 1) | both `data/*.csv`, `all_csv_nlp/` | printed lexical statistics, comparison plots (PNGs in the working directory) |
| 6 | `05_combined_dataset.ipynb` | both `data/*.csv` | `combined_tfidf_results.csv` |
| 7 | `06_q3_chinese_vs_translation.ipynb` (Q3) | `mentalHealth_bt.json`, `data/eatd.csv`, `data/eatd_sds_scores.csv` | `q3_tfidf_results.csv` |
| 8 | `07_length_topic_matching.ipynb` (Task 3 intervention) | both `data/*.csv`, `all_csv_nlp/`, both `*_transformer_results.csv` (learning rates) | `matching_corpus_auroc.csv`, `matching_tfidf_runs.csv`, `matching_transformer_runs.csv`, `matching_summary.csv`, `report/figs/matching_results.png` |

Steps 1 and 3 can run in either order; step 4 needs the learning rates selected in steps 2 and 3
(otherwise it silently falls back to lr = 2e-5 and the numbers differ from the report). Steps 5-7
are independent of each other and of steps 2 and 4. Step 8 reads the learning rates selected in steps 2
and 3; its RoBERTa section takes about an hour on an RTX 4090 (set `RUN_TRANSFORMERS = False` to reuse the
committed `matching_transformer_runs.csv`).

## Where each reported result comes from

| Report content | Produced by |
|---|---|
| DAIC-WOZ TF-IDF + LR row (within-dataset table) | `01_daicwoz.ipynb` |
| DAIC-WOZ BERT/RoBERTa rows + learning-rate sensitivity | `01_daicwoz_bert.ipynb` → `daicwoz_transformer_results.csv`, `daicwoz_multiseed_runs.csv` |
| EATD TF-IDF + LR row | `02_eatd.ipynb` |
| EATD BERT/RoBERTa rows + learning-rate sensitivity | `02_eatd.ipynb` → `eatd_transformer_results.csv`, `eatd_multiseed_runs.csv` |
| Cross-dataset tables (both directions) | `03_cross_dataset.ipynb` → `cross_tfidf_results.csv`, `cross_transformer_runs.csv` |
| Within-dataset results figure (`report/figs/within_dataset_results.png`) | `analysis/make_within_fig.py` (reads the two multiseed CSVs) |
| Task 1 lexical statistics and MiniLM embedding plots | `04_linguistic_analysis.ipynb` |
| Combined-dataset table | `05_combined_dataset.ipynb` → `combined_tfidf_results.csv` |
| Q3 table (Chinese vs. translations) | `06_q3_chinese_vs_translation.ipynb` → `q3_tfidf_results.csv` |
| Length- and topic-matching table and figure (`report/report_matching.tex`, `report/figs/matching_results.png`) | `07_length_topic_matching.ipynb` → `matching_summary.csv` (per-run rows in `matching_tfidf_runs.csv`, `matching_transformer_runs.csv`, corpus classifier in `matching_corpus_auroc.csv`); figure redrawn by `analysis/make_matching_fig.py` |
| Task 1 LDA topic table and OpenAI (`text-embedding-3-small`) numbers; Task 3 LLM ratings | analysis scripts still to be integrated from the team (require the OpenAI API and the cached ratings) |

## Reproducibility notes

- Python 3.12, dependencies pinned in `uv.lock` (PyTorch cu128 wheels on Linux/Windows).
- The committed result CSVs and notebook outputs come from a single end-to-end pipeline run
  (notebooks 01 → 01b → 02 → 03) on an NVIDIA RTX 4090 in December 2026. Deterministic kernels
  make reruns on the same hardware + pinned versions identical; other GPU models drift slightly,
  so compare 5-seed means rather than single runs.
- Transformer training sets fixed seeds plus deterministic cuBLAS/cuDNN kernels
  (`CUBLAS_WORKSPACE_CONFIG`, `torch.use_deterministic_algorithms(True)`); these are set
  before any CUDA initialization, so don't run other torch code first in the same kernel.
- Decision thresholds are always chosen on source data only (dev split or out-of-fold
  predictions), never on the test set.
