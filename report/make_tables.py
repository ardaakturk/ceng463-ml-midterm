"""Turn the result CSVs written by the notebooks into LaTeX tables for the report.

Run from the project root after all notebooks have been executed:
    .venv/bin/python report/make_tables.py
Each table is written to report/tables/<name>.tex and included in main.tex with \\input.
Tables whose CSV does not exist yet are skipped with a message.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "tables"
OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def latex_escape(text):
    text = str(text)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), (">=", r"$\geq$"), ("<=", r"$\leq$")]:
        text = text.replace(a, b)
    return text


def write_table(name, csv, caption, columns=None, rename=None, index=True, decimals=4,
                resize=False, transpose=False, index_name=None, header_rows=1, post=None):
    path = RESULTS / csv
    if not path.exists():
        print(f"skip {name}: {csv} not found")
        return
    if header_rows == 2:
        df = pd.read_csv(path, header=[0, 1], index_col=0)
        df.index.name = None
    else:
        df = pd.read_csv(path, index_col=0 if index else None)
    if post:
        df = post(df)
    if columns:
        df = df[columns]
    if rename:
        df = df.rename(columns=rename)
    if transpose:
        df = df.T
    df = df.map(lambda v: f"{v:.{decimals}f}" if isinstance(v, float) and v == v
                and not float(v).is_integer() else ("" if v != v else v))
    df = df.map(lambda v: re.sub(r"np\.float64\(([^)]*)\)", lambda m: f"{float(m.group(1)):.4g}", v)
                if isinstance(v, str) else v)
    df.index = [latex_escape(i) for i in df.index]
    df.columns = [latex_escape(c) for c in df.columns]
    df = df.map(latex_escape)
    body = df.to_latex(index=index, escape=False, column_format="l" + "r" * len(df.columns)
                       if index else "l" * len(df.columns))
    body = body.replace("\\begin{tabular}", "\\begin{tabular}", 1)
    if resize:
        body = "\\resizebox{\\linewidth}{!}{%\n" + body + "}\n"
    tex = ("\\begin{table}[H]\n\\centering\n\\small\n"
           f"\\caption{{{caption}}}\n\\label{{tab:{name}}}\n{body}\\end{{table}}\n")
    (OUT / f"{name}.tex").write_text(tex)
    print(f"wrote {name}")


# ---------------------------------------------------------------- Q1
write_table("q1_audit", "q1_audit_bank.csv", "Bank Marketing audit (full dataset).", resize=True)
write_table("q1_split", "q1_split_summary.csv", "Partition sizes and class proportions (seed 42).")
write_table("q1_sampling", "q1_sampling_comparison.csv",
            "Deviation of the \\emph{yes} rate from the full data (percentage points), 200 seeds.",
            index=False)
write_table("q1_leakage", "q1_leakage_demo_summary.csv",
            "Controlled leakage demonstration, 5-fold CV on train. The INVALID pipeline is shown only to illustrate leakage.")

# ---------------------------------------------------------------- Q2
write_table("q2_cv", "q2_cv_summary.csv", "Q2 classifiers: 5-fold CV on train (default 0.5 rule), mean and std.",
            transpose=True)
write_table("q2_val", "q2_validation_metrics.csv", "Q2 classifiers on validation (default 0.5 rule).", transpose=True)
write_table("q2_classwise", "q2_classwise_errors.csv", "Class-wise errors on validation (default 0.5 rule).")
write_table("q2_classweight", "q2_class_weight_effect.csv",
            "Controlled intervention: class weighting for Logistic Regression (same C, folds, preprocessing).",
            transpose=True)
write_table("q2_threshold", "q2_threshold_effect.csv",
            "Decision thresholds chosen on out-of-fold predictions, measured on validation.", transpose=True)
write_table("q2_operating", "q2_operating_points.csv",
            "Operating points of the selected Logistic Regression on validation.", resize=True)
write_table("q2_coef", "q2_logreg_top_coefficients.csv", "Largest Logistic Regression coefficients.")
write_table("q2_profile", "q2_error_profile.csv", "Profile of each outcome group on validation (frozen LR).")
write_table("q2_examples", "q2_error_examples.csv", "The 12 most confident validation errors of the frozen LR.",
            resize=True)

# ---------------------------------------------------------------- Q3
write_table("q3_audit", "q3_audit_housing.csv", "California Housing audit (full dataset).", resize=True)
write_table("q3_corr", "q3_high_correlation_pairs.csv", "Predictor pairs with $|r| \\geq 0.5$ (train).",
            index=False, rename={"level_0": "feature 1", "level_1": "feature 2"})
write_table("q3_outliers", "q3_outliers.csv", "Extreme values per feature (train).")
write_table("q3_results", "q3_regression_results.csv",
            "Regression models: CV RMSE on train and validation MAE/RMSE/$R^2$ (target in \\$100,000).",
            resize=True)
write_table("q3_coef", "q3_coefficients.csv", "Standardized coefficients of OLS, Ridge and Lasso.")
write_table("q3_residuals", "q3_largest_residuals.csv", "Largest absolute validation residuals of the best model.",
            resize=True)

# ---------------------------------------------------------------- Q4
write_table("q4_criterion", "q4_dt_criterion_comparison.csv", "Decision tree: best configuration per criterion.",
            index=False, resize=True)
write_table("q4_paths", "q4_small_tree_paths.csv", "Decision paths of the depth-3 tree (train counts and actual subscription rate).",
            index=False, resize=True)
write_table("q4_rf", "q4_rf_one_at_a_time.csv", "Random Forest: one hyperparameter varied at a time.", index=False)
write_table("q4_comparison", "q4_comparison.csv", "Tree ensembles vs. the Q2 reference (validation; times single-core).",
            transpose=True, resize=True)
write_table("q4_importance", "q4_feature_importance.csv",
            "Built-in (impurity, train) vs. permutation importance (PR-AUC drop, validation), shares of total.",
            header_rows=2, post=lambda d: d.set_axis(["RF impurity", "RF permutation", "GB impurity", "GB permutation"], axis=1))

# ---------------------------------------------------------------- Q5
write_table("q5_cv", "q5_cv_summary.csv", "Finalized candidates: Macro-F1 across the 5 CV folds.",
            header_rows=2, post=lambda d: d.set_axis(["@0.5 mean", "@0.5 std", "frozen threshold mean", "frozen threshold std"], axis=1))
write_table("q5_robustness", "q5_robustness_summary.csv",
            "Validation Macro-F1 under missing-feature corruption (mean over 5 corruptions; share of feature values missing).",
            header_rows=2, post=lambda d: d["mean"].set_axis(["0%", "10%", "20%", "30%", "40%"], axis=1))
write_table("q5_bootstrap", "q5_paired_bootstrap.csv", "Paired bootstrap (2000 resamples, unit = client).",
            resize=True)
write_table("q5_selection", "q5_selection_table.csv", "Multi-criteria selection table: measured criteria and judgement scores.",
            columns=["val_macro_f1", "robustness_retention", "interpretability_1to5", "simplicity_1to5",
                     "train_seconds", "inference_ms_per_1000"],
            rename={"val_macro_f1": "val Macro-F1", "robustness_retention": "robustness", "interpretability_1to5": "interpret. (1-5)",
                    "simplicity_1to5": "simplicity (1-5)", "train_seconds": "train s", "inference_ms_per_1000": "ms/1000"})
write_table("q5_selection_scaled", "q5_selection_table.csv",
            "Criteria rescaled to [0, 1] (1 = best) and the weighted score with the baseline weights.",
            columns=["score_performance", "score_robustness", "score_interpretability", "score_inference_cost",
                     "score_simplicity", "score_training_cost", "weighted_score"],
            rename={"score_performance": "perform.", "score_robustness": "robust.", "score_interpretability": "interpret.",
                    "score_inference_cost": "inference", "score_simplicity": "simplicity", "score_training_cost": "training",
                    "weighted_score": "weighted"})
write_table("q5_sensitivity", "q5_sensitivity_one_at_a_time.csv", "Weight sensitivity: one weight changed at a time.",
            index=False)
write_table("q5_test", "q5_test_results.csv", "Final, single evaluation of the frozen candidates on the test set.",
            transpose=True, resize=True)
write_table("q3_test", "q3_test_results.csv",
            "Q3: final, single evaluation of the regression models on the test set (target in \\$100,000).",
            resize=True)
