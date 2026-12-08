# CENG 463 – Machine Learning Take-Home Midterm

Full machine-learning workflow on two datasets:

- **Classification (Q1, Q2, Q4, Q5):** UCI Bank Marketing (id 222), target `y` (term-deposit subscription).
- **Regression (Q3):** California Housing (scikit-learn), target median house value in $100,000.

Report: `report/main.pdf` (LaTeX source `report/main.tex`).

## Repository structure

```
src/                 shared code: data loading, audit, split, preprocessing, evaluation
notebooks/
  01_data_preparation.ipynb   Q1  data audit, split, leakage-safe preprocessing, leakage demo
  02_classification.ipynb     Q2  Dummy, Logistic Regression, Categorical NB, k-NN
  03_regression.ipynb         Q3  regression, complexity curves, Ridge/Lasso, residuals
  04_trees_ensembles.ipynb    Q4  decision tree, random forest, AdaBoost, gradient boosting
  05_model_selection.ipynb    Q5  robustness, paired bootstrap, multi-criteria selection, final test
  report_notes.md             notes for report sections without a notebook
results/
  tables/  figures/           every table and figure used in the report
  candidates/<model>/         frozen classifiers: params.json (hyperparameters + threshold),
                              per-fold CV scores, out-of-fold predictions
  q5_frozen_selection.json    selection rule frozen before the test evaluation
report/                       LaTeX report, table generator, note transfer script
LLM_USAGE.md                  LLM usage log
```

## Reproducing the results

Requirements: Python 3.13 (see `pyproject.toml` / `uv.lock`, or `requirements.txt`).

```bash
uv sync                      # or: python -m venv .venv && pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_preparation.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_classification.ipynb
jupyter nbconvert --to notebook --execute --inplace 04_trees_ensembles.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_model_selection.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_regression.ipynb
cd ..
python report/make_tables.py        # CSV results -> report/tables/*.tex
python report/transfer_notes.py     # notebook notes -> report/notes/*.tex
cd report && latexmk -pdf main.tex
```

Notebooks 02 → 04 → 05 must run in this order: 05 loads the candidates frozen by 02 and 04.
The datasets are downloaded on the first run and cached in `data/raw/`.
Fitted models (`*.joblib`) are not committed; the notebooks recreate them.

Random seed: 42 everywhere (split, CV folds, models, bootstrap, corruptions).
Environment used: Apple M2 Pro (10 cores, 16 GB), macOS 26.7, Python 3.13.9, scikit-learn 1.9.1, pandas 3.1.1.
The full run takes about 25 minutes on this machine (most of it in notebook 04).
