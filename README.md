# InjectGuard

Defensive text-mining project for detecting prompt-injection and jailbreak prompts with classical classifiers.

This repository contains the course project code, aggregate experiment results, figures, and the submitted final report. It does **not** redistribute lecture slides or the raw prompt corpora, because those files contain full jailbreak and injection examples.

## What the project does

The system classifies a prompt as benign, prompt injection, or jailbreak. It uses methods from a Web Mining course:

- TF-IDF and bag-of-words features
- Multinomial Naive Bayes, decision trees, linear SVM, k-nearest neighbors, bagging, and AdaBoost
- Association-rule mining for interpretation
- Held-out evaluation, ablation, cross-dataset transfer, and robustness checks

The work is detection only. It does not generate attacks or query live language models.

## Repository layout

- `src/` experiment code
- `results/tables/` aggregate metrics
- `results/figures/` plots used in the report
- `Final Submission/` submitted report PDF
- `data/processed/dataset_stats.json` cleaned-corpus counts only

## Reproduce the experiments

```powershell
python src/download_data.py
python src/prepare_data.py
python src/run_experiments.py
python src/quality_experiments.py
python src/make_figures.py
```

The download step fetches the public datasets from Hugging Face:

- [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections)
- [jackhhao/jailbreak-classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification)

## Safety note

Do not commit `data/raw/` or `data/processed/*.csv`. Those files contain the original prompt text. Keep experiments on the public labeled datasets, and do not use this repository to craft or publish new attack prompts.
