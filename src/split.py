"""The single, fixed train/validation/test split used by Q1, Q2, Q4 and Q5."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

RANDOM_SEED = 42
TEST_SIZE = 0.20  # fraction of the full dataset
VALIDATION_SIZE = 0.20  # fraction of the full dataset
N_CV_FOLDS = 5


def split_features_target(
    df: pd.DataFrame, target_column: str, positive_label: str = "yes"
):
    """Separate features from the target and encode the target as 1 (positive) / 0."""
    X = df.drop(columns=target_column)
    y = (df[target_column] == positive_label).astype(int)
    return X, y


def make_train_val_test_split(X, y, seed: int = RANDOM_SEED, stratify: bool = True):
    """Split into train (60%), validation (20%) and test (20%).

    First the test set is cut off, then the rest is split into train and validation.
    With stratify=True, every part keeps the class proportions of the full data.
    """
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=y if stratify else None,
    )
    # Validation must be 20% of the FULL data, which is 25% of the remaining 80%.
    relative_val_size = VALIDATION_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=relative_val_size,
        random_state=seed,
        stratify=y_dev if stratify else None,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_cv_splitter(seed: int = RANDOM_SEED) -> StratifiedKFold:
    """The cross-validation scheme for all tuning and comparisons on the training set.

    Stratified, shuffled 5-fold CV with a fixed seed: every call returns a splitter
    that produces exactly the same folds, so all models are compared on the same data.
    """
    return StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
