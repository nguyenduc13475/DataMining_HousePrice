"""Dataset loading, column normalization and descriptive statistics."""

import re
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "ames.csv"


def canonical(s):
    s = re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
    return s


def read_dataset(path=DATA):
    p = Path(path)
    df = pd.read_csv(p, low_memory=False)
    df.columns = [canonical(x) for x in df.columns]
    df = df.rename(columns={"saleprice": "sale_price"})
    X = df.drop(columns=["sale_price", "pid", "order"])
    X["ms_subclass"] = X["ms_subclass"].astype(str).astype(object)
    return X, df.sale_price.astype(float)


def summarize(X, y):
    return {
        "rows": len(y),
        "predictors": int(X.shape[1]),
        "target_min": float(y.min()),
        "target_median": float(y.median()),
        "target_max": float(y.max()),
        "target_missing": int(y.isna().sum()),
        "missing_top": {
            k: round(float(v), 5)
            for k, v in X.isna().mean().sort_values(ascending=False).head(15).items()
        },
        "unique_neighborhoods": int(X["neighborhood"].nunique()),
    }
