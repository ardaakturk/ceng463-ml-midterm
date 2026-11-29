"""Per-column data audit, reused for every dataset in the project."""
import pandas as pd


def build_audit_table(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize type, missingness, cardinality and range for each column."""
    rows = []
    for column in df.columns:
        series = df[column]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        rows.append({
            "column": column,
            "type": "numeric" if is_numeric else "categorical",
            "missing": int(series.isna().sum()),
            "missing_pct": round(100 * series.isna().mean(), 2),
            "unique": series.nunique(),
            "min": series.min() if is_numeric else None,
            "max": series.max() if is_numeric else None,
            "most_frequent": series.mode().iloc[0],
        })
    return pd.DataFrame(rows).set_index("column")