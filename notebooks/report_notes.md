# Report notes (sections that have no notebook cell)

Write under each heading. Everything under a heading is copied into the report as is.
Use "- " for bullet points and leave an empty line between paragraphs.

## Introduction

This study follows the full machine-learning workflow on two real datasets, with a fixed and leakage-safe evaluation protocol. The research questions follow the five exam questions:

- Q1: How can the data be partitioned and preprocessed so that the reported results are trustworthy, and how large is the effect of leakage?
- Q2: How do Logistic Regression, Categorical Naive Bayes and k-NN compare with a majority baseline, and how do class imbalance and the decision threshold affect them?
- Q3: How do model complexity and regularization affect the prediction of a continuous target?
- Q4: How do a single decision tree, bagging and boosting compare in performance, cost and interpretability?
- Q5: Which classifier should be selected when robustness, uncertainty and cost are considered together?

## Methods

- Classification (Q1, Q2, Q4, Q5): Bank Marketing, target `y` (term-deposit subscription). `duration` is excluded because it is known only after the call. Numeric features: median imputation with a missing indicator (pdays = −1 is treated as missing) and standardization (not for trees); categorical features: a "missing" category and one-hot encoding with unknown categories ignored. Categorical Naive Bayes uses binned numeric features and integer category codes instead.
- Q2 models: majority-class Dummy, Logistic Regression, Categorical Naive Bayes, k-NN. Q4 models: Decision Tree, Random Forest, AdaBoost, Gradient Boosting, with the Q2 Logistic Regression as the reference.
- Regression (Q3): California Housing, target median house value ($100,000). Models: Dummy (mean), OLS, Ridge, Lasso, Decision Tree, Random Forest; linear models are standardized inside the pipeline.
- Q5: five finalized candidates (Logistic Regression, Categorical NB, Decision Tree, Random Forest, Gradient Boosting); robustness to missing feature values, a paired bootstrap for a model difference, a weighted multi-criteria selection with a sensitivity analysis, and one final test evaluation.

## Validation scheme

- Fixed 60/20/20 train/validation/test split with seed 42, made before any fitting (stratified for classification, random for regression).
- All preprocessing is inside scikit-learn pipelines, so it is fitted only on the training data or on the training folds during cross-validation.
- Hyperparameters are chosen by 5-fold cross-validation on the training set (stratified and shuffled for classification, seed 42), with Macro-F1 as the selection metric for classification and RMSE for regression. Search spaces are listed in the search-space table (Section 4).
- Each finalized classifier's decision threshold is tuned on its out-of-fold predictions (maximum Macro-F1) and frozen; validation and test are never used to choose it.
- The validation set is used only for analysis (metrics, error analysis, importance, robustness, bootstrap). The test set is used once, after the candidates, thresholds and selection rule were frozen.

## Limitations

- A single split and a single seed were used, so the variation caused by the choice of split and seed is not measured.
- The hyperparameter grids are limited.
- The decision thresholds were chosen on out-of-fold predictions, so the CV scores at the tuned thresholds are slightly optimistic.
- Many models were compared; selecting the one that looks best may partly depend on chance. The differences between the best models are at the noise level.
- In California Housing the target is capped at $500,000, so the true value of the most expensive houses is unknown.
- One bank, one country, one period: the results cannot be generalized to another bank or another period.

## LLM Usage Disclosure

LLMs were used only for coding, debugging, environment setup and explanations, as allowed by the exam rules. Tools: Claude in the browser (claude.ai) and Claude Code (command-line assistant).

- Code: Claude wrote most of the code in `src/` (data loading, audit, split, preprocessing, evaluation helpers) and the notebook cells, following my requests and design decisions, and fixed bugs I found while running them.
- Explanations: concepts such as pipelines and leakage, fit/transform, cross-validation and GridSearchCV, metrics (precision, recall, F1, ROC-AUC, PR-AUC), decision thresholds, bias–variance, regularization, bagging/boosting and the bootstrap.
- Report support: Claude built the LaTeX skeleton and generated the tables and figures from the saved results. For some notes Claude prepared an outline with the relevant numbers and I filled in the content; for others (Introduction, Methods, Validation scheme and several result summaries) Claude drafted factual summaries of the results, without interpretation, which I reviewed. Claude also transferred my notebook notes into the report word for word (formatting only), checked them for factual errors, made small factual, precision and language corrections, and translated the notes I wrote in Turkish into English.
- Example prompts: "Can you explain build_preprocessor?", "Why did the valid and the leaky pipeline give identical scores?", "Check my note under Cell 13."
- All interpretations and conclusions in this report are my own; all reported numbers come from the executed notebooks.
