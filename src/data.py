"""Dataset loading helpers shared by all notebooks."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

BANK_UCI_ID = 222
BANK_CSV_PATH = RAW_DATA_DIR / "bank_marketing.csv"
BANK_VARIABLES_PATH = RAW_DATA_DIR / "bank_marketing_variables.csv"
TARGET_COLUMN = "y"


def load_bank_marketing() -> pd.DataFrame:
    """Return the Bank Marketing dataset (features + target) as one DataFrame.

    The first call downloads it from the UCI repository and saves a raw copy
    to data/raw/. Later calls read that local copy, so every notebook uses
    exactly the same data, even offline.
    """
    if not BANK_CSV_PATH.exists():
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=BANK_UCI_ID)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(BANK_CSV_PATH, index=False)
        dataset.variables.to_csv(BANK_VARIABLES_PATH, index=False)

    df = pd.read_csv(BANK_CSV_PATH)
    # ucimlrepo labels this column "day_of_week", but it holds the day of the month (1–31).
    return df.rename(columns={"day_of_week": "day_of_month"})

# --------------------------------------------------------------- Q3 regression data
HOUSING_CSV_PATH = RAW_DATA_DIR / "california_housing.csv"
HOUSING_TARGET = "MedHouseVal"  # median house value per block group, in units of $100,000


def load_california_housing() -> pd.DataFrame:
    """Return the California Housing regression dataset (8 numeric features + target).

    Same caching idea as load_bank_marketing(): the first call downloads it through
    scikit-learn and saves a raw copy to data/raw/; later calls read that copy.
    """
    if not HOUSING_CSV_PATH.exists():
        from sklearn.datasets import fetch_california_housing

        frame = fetch_california_housing(as_frame=True).frame
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_csv(HOUSING_CSV_PATH, index=False)
    return pd.read_csv(HOUSING_CSV_PATH)
