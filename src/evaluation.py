"""Regression evaluation metrics for Ames Housing."""

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)


def mape_pct(y, p):
    return float(mean_absolute_percentage_error(y, p) * 100)


def metrics(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)

    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(root_mean_squared_error(y, p)),
        "r2": float(r2_score(y, p)),
        "mape_pct": mape_pct(y, p),
        "rmsle": (
            float(root_mean_squared_log_error(y, p))
            if np.all(y >= 0) and np.all(p >= 0)
            else None
        ),
    }
