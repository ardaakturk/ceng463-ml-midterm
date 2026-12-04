"""Shared tuning and evaluation helpers for Questions 2, 4 and 5.

Every classifier goes through the same steps, so all of them are compared under
one protocol:

1. tune():        GridSearchCV on the training set, with the project's fixed CV
                  folds (make_cv_splitter) and Macro-F1 as the selection metric.
2. save_candidate(): the chosen configuration is "frozen": its hyperparameters,
                  per-fold CV scores and out-of-fold (OOF) predictions are written
                  to results/candidates/<name>/, and the pipeline refitted on the
                  full training set is saved, so Q4/Q5 reuse exactly this model.
3. classification_metrics(): one metric definition used everywhere.
4. Decision threshold: predict() says "yes" above probability 0.5, which is not
   equally good for every model. Each candidate's threshold is tuned on its OOF
   predictions (max Macro-F1) and frozen with it, so models are compared at their
   own best operating point. Validation and test are never used to choose it.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV

from src.data import PROJECT_ROOT
from src.split import make_cv_splitter

SELECTION_METRIC = "f1_macro"
CLASS_NAMES = ["no", "yes"]  # label 0, label 1

RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
CANDIDATES_DIR = RESULTS_DIR / "candidates"


# --------------------------------------------------------------------------- tuning

def tune(pipeline, param_grid, X_train, y_train, n_jobs=-1) -> GridSearchCV:
    """Try every combination in param_grid with 5-fold CV on the training set.

    Each combination is fitted on 4 folds and scored (Macro-F1) on the 5th, for all
    5 folds. The best mean score wins, and that configuration is refitted on the
    whole training set (search.best_estimator_).
    """
    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=make_cv_splitter(),
        scoring=SELECTION_METRIC,
        n_jobs=n_jobs,
        return_train_score=True,  # lets us compare train vs. CV score (overfitting)
    )
    search.fit(X_train, y_train)
    return search


def _readable(value):
    """Show None as 'None' instead of pandas' NaN in result tables."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "None"
    return value


def grid_results_table(search: GridSearchCV) -> pd.DataFrame:
    """One row per hyperparameter combination, best first."""
    results = pd.DataFrame(search.cv_results_)
    table = pd.DataFrame()
    for column in results.columns:
        if column.startswith("param_"):
            name = column.removeprefix("param_").removeprefix("model__")
            table[name] = results[column].map(_readable)
    table["train_macro_f1"] = results["mean_train_score"]
    table["cv_macro_f1"] = results["mean_test_score"]
    table["cv_macro_f1_std"] = results["std_test_score"]
    table["fit_seconds"] = results["mean_fit_time"]
    table["rank"] = results["rank_test_score"]
    return table.sort_values("rank").reset_index(drop=True).round(4)


# -------------------------------------------------------------------------- metrics

def positive_scores(model, X) -> np.ndarray:
    """Predicted probability of the positive class ("yes")."""
    return model.predict_proba(X)[:, 1]


def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy, Macro-F1, per-class precision/recall/F1 and, given scores, ROC/PR-AUC.

    zero_division=0: a model that never predicts "yes" (the dummy) gets precision 0
    for that class instead of a warning.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    for i, name in enumerate(CLASS_NAMES):
        metrics[f"precision_{name}"] = precision[i]
        metrics[f"recall_{name}"] = recall[i]
        metrics[f"f1_{name}"] = f1[i]
    if y_score is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_score)
        metrics["pr_auc"] = average_precision_score(y_true, y_score)
    return metrics


def predict_with_threshold(model, X, threshold=None) -> np.ndarray:
    """Class predictions. threshold=None uses the model's own predict() (0.5 rule);
    otherwise "yes" whenever the predicted probability is >= threshold."""
    if threshold is None:
        return model.predict(X)
    return (positive_scores(model, X) >= threshold).astype(int)


def evaluate(model, X, y, threshold=None) -> dict:
    """Metrics of an already fitted model on (X, y), e.g. the validation set."""
    y_pred = predict_with_threshold(model, X, threshold)
    return classification_metrics(y, y_pred, positive_scores(model, X))


# ----------------------------------------------------------------------- thresholds

def threshold_curve(y_true, y_score) -> pd.DataFrame:
    """Metrics for every possible threshold at once ("yes" if score >= threshold).

    Sorting the scores from high to low and lowering the threshold one distinct
    score at a time, the counts TP/FP only grow; cumulative sums give the confusion
    matrix at every threshold without re-predicting.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    order = np.argsort(-y_score, kind="mergesort")
    scores, labels = y_score[order], y_true[order]
    last_of_each_score = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]

    tp = np.cumsum(labels)[last_of_each_score]
    fp = (last_of_each_score + 1) - tp
    positives, negatives = labels.sum(), len(labels) - labels.sum()
    fn, tn = positives - tp, negatives - fp

    f1_yes = 2 * tp / (2 * tp + fp + fn)
    f1_no = 2 * tn / (2 * tn + fn + fp)
    return pd.DataFrame({
        "threshold": scores[last_of_each_score],
        "predicted_yes": tp + fp,
        "recall_yes": tp / positives,
        "precision_yes": tp / (tp + fp),
        "false_positive_rate": fp / negatives,
        "f1_yes": f1_yes,
        "macro_f1": (f1_yes + f1_no) / 2,
    })


def best_macro_f1_threshold(y_true, y_score) -> float:
    """Threshold that maximizes Macro-F1 (choose it on OOF predictions, never on
    validation or test)."""
    curve = threshold_curve(y_true, y_score)
    return float(curve.loc[curve["macro_f1"].idxmax(), "threshold"])


def threshold_for_recall(y_true, y_score, target_recall) -> float:
    """Highest threshold whose recall on "yes" reaches target_recall, i.e. the
    fewest "yes" predictions (calls) that still find that share of subscribers."""
    curve = threshold_curve(y_true, y_score)
    reaching = curve[curve["recall_yes"] >= target_recall]
    return float(reaching["threshold"].max())


# ----------------------------------------------------------- out-of-fold predictions

def cross_validated_predictions(estimator, X, y, n_jobs=-1):
    """Out-of-fold (OOF) predictions of one fixed configuration.

    For each of the 5 project folds, a fresh copy of the pipeline is fitted on the
    other 4 folds and predicts the held-out fold. Every training row is therefore
    predicted exactly once, by a model that never saw it.

    Returns (oof, fold_scores):
      oof          one row per training example: fold, y_true, y_pred, y_score
      fold_scores  one row per fold: all classification_metrics on that fold
    """
    folds = list(make_cv_splitter().split(X, y))

    def fit_and_predict(train_idx, test_idx):
        model = clone(estimator).fit(X.iloc[train_idx], y.iloc[train_idx])
        held_out = X.iloc[test_idx]
        return model.predict(held_out), positive_scores(model, held_out)

    outputs = Parallel(n_jobs=n_jobs)(
        delayed(fit_and_predict)(train_idx, test_idx) for train_idx, test_idx in folds
    )

    oof_parts, fold_rows = [], []
    for fold, ((_, test_idx), (y_pred, y_score)) in enumerate(zip(folds, outputs), start=1):
        y_true = y.iloc[test_idx]
        oof_parts.append(pd.DataFrame(
            {"fold": fold, "y_true": y_true, "y_pred": y_pred, "y_score": y_score},
            index=y_true.index,
        ))
        fold_rows.append({"fold": fold, **classification_metrics(y_true, y_pred, y_score)})

    oof = pd.concat(oof_parts).loc[X.index]  # back to the original row order
    fold_scores = pd.DataFrame(fold_rows).set_index("fold")
    return oof, fold_scores


# ------------------------------------------------------------- freezing candidates

def save_candidate(name, estimator, X_train, y_train, selected_params=None):
    """Freeze a finalized candidate so that later questions reuse exactly this model.

    Writes to results/candidates/<name>/:
      params.json            chosen hyperparameters + CV summary + training time
                             + decision threshold tuned on the OOF predictions
      cv_fold_scores.csv     per-fold metrics (Q5a: mean and std across folds)
      oof_predictions.csv    out-of-fold predictions (Q5c: paired bootstrap)
      model.joblib           pipeline refitted on the full training set
                             (Q5b robustness, Q5e final test; not committed to git)

    Returns the refitted pipeline and the per-fold scores.
    """
    out_dir = CANDIDATES_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    oof, fold_scores = cross_validated_predictions(estimator, X_train, y_train)

    start = time.perf_counter()
    fitted = clone(estimator).fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    # A constant score (the dummy) has nothing to tune: keep the default rule.
    if oof["y_score"].nunique() > 1:
        threshold = best_macro_f1_threshold(oof["y_true"], oof["y_score"])
        oof_macro_f1_tuned = classification_metrics(
            oof["y_true"], (oof["y_score"] >= threshold).astype(int))["macro_f1"]
    else:
        threshold, oof_macro_f1_tuned = None, None

    summary = {
        "name": name,
        "selection_metric": SELECTION_METRIC,
        "selected_params": selected_params or {},
        "cv_macro_f1_mean": round(float(fold_scores["macro_f1"].mean()), 4),
        "cv_macro_f1_std": round(float(fold_scores["macro_f1"].std(ddof=1)), 4),
        # Not rounded: the threshold is an exact score value (e.g. 2/3 for k-NN with
        # k=3), and a rounded 0.666667 would no longer include those scores.
        "decision_threshold": threshold,
        "oof_macro_f1_at_threshold": (
            None if oof_macro_f1_tuned is None else round(float(oof_macro_f1_tuned), 4)),
        "train_fit_seconds": round(fit_seconds, 3),
    }
    (out_dir / "params.json").write_text(json.dumps(summary, indent=2, default=str))
    fold_scores.to_csv(out_dir / "cv_fold_scores.csv")
    oof.to_csv(out_dir / "oof_predictions.csv")
    joblib.dump(fitted, out_dir / "model.joblib")
    return fitted, fold_scores


def load_candidate(name):
    """Load a frozen candidate: (fitted pipeline, params.json contents)."""
    out_dir = CANDIDATES_DIR / name
    model = joblib.load(out_dir / "model.joblib")
    summary = json.loads((out_dir / "params.json").read_text())
    return model, summary


def load_oof(name) -> pd.DataFrame:
    """Out-of-fold predictions saved by save_candidate()."""
    return pd.read_csv(CANDIDATES_DIR / name / "oof_predictions.csv", index_col=0)
