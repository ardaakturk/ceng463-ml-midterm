"""Leakage-safe preprocessing for the Bank Marketing classification task.

Every step that learns something from data (medians, means, standard deviations,
category lists) lives inside a scikit-learn Pipeline, so it is fitted only on the
data passed to .fit() — the training set, or the training folds during CV.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

NUMERIC_FEATURES = ["age", "balance", "day_of_month", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
]
# Known only after the call has ended, so it cannot be used during prediction.
# Columns not listed above are dropped by the ColumnTransformer (remainder="drop").
EXCLUDED_FEATURES = ["duration"]

PDAYS_NEVER_CONTACTED = -1


def mark_never_contacted_as_missing(X: pd.DataFrame) -> pd.DataFrame:
    """Replace the pdays sentinel -1 ("never contacted") with NaN.

    -1 is a code, not a number of days. Turning it into NaN lets the imputer
    add an explicit "was never contacted" indicator column instead.
    This is a fixed rule that learns nothing from the data, so it cannot leak.
    """
    X = X.copy()
    X["pdays"] = X["pdays"].replace(PDAYS_NEVER_CONTACTED, np.nan)
    return X


def build_preprocessor(
    scale_numeric: bool = True, numeric_features: list[str] | None = None
) -> ColumnTransformer:
    """Return an unfitted preprocessing step for numeric and categorical columns.

    numeric_features defaults to NUMERIC_FEATURES. It is only overridden in the
    Q1(d) leakage demonstration, to add the excluded `duration` column on purpose.
    """

    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES

    numeric_steps = [
        (
            "mark_never_contacted",
            FunctionTransformer(
                mark_never_contacted_as_missing, feature_names_out="one-to-one"
            ),
        ),
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric_features),
            ("categorical", Pipeline(categorical_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )



def build_nb_preprocessor(n_bins: int = 10, strategy: str = "quantile") -> ColumnTransformer:
    """Return an unfitted preprocessing step that feeds CategoricalNB.

    CategoricalNB models each feature as a set of categories, so every column is
    turned into integer category codes:
    - numeric columns are cut into n_bins bins whose edges are learned on the
      training data ("quantile": equal-count bins, "uniform": equal-width bins).
      With quantile bins, the sentinel pdays=-1 (82% of rows) and previous=0 end up
      in a bin of their own, because sklearn drops bins of zero width.
    - categorical columns get "missing" for NaN, then an integer code per category.
      A category never seen in training has no code; it is mapped to the most
      frequent training category. (A reserved extra code would not be neutral:
      with Laplace smoothing an unseen value is ~7x more likely under the smaller
      "yes" class, simply because that class has fewer training rows.)
    No scaling: bin membership depends only on the order of the values.
    """
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy=strategy)),
    ]
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)),
        ("unseen_to_mode", SimpleImputer(strategy="most_frequent")),
    ]
    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("categorical", Pipeline(categorical_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
