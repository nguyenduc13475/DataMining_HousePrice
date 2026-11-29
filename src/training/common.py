"""Shared utilities for regression experiments."""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_validate

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import read_dataset
from src.evaluation import mape_pct, metrics
from src.protocol import CV_FOLDS, CV_SEED, holdout_indices, make_cv

RESULTS_DIR = ROOT / "results" / "research"
FIGURES_DIR = ROOT / "report" / "figures"

CV_DESC = (
    f"KFold(n_splits={CV_FOLDS}, shuffle=True, "
    f"random_state={CV_SEED}) over development rows"
)

SEED_ESTIMATOR = 42
SEED_SEARCH = 42

FEATURE_MODES = ("none", "nonlinear", "all")

FEATURE_MODE_PARAM = "regressor__preprocess__feature_builder__mode"


def load_dev_test():
    X, y = read_dataset()
    dev_idx, test_idx = holdout_indices(len(y))

    return (
        X.iloc[dev_idx],
        y.iloc[dev_idx],
        X.iloc[test_idx],
        y.iloc[test_idx],
    )


USD_SCORERS = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
    "mape": make_scorer(mape_pct, greater_is_better=False),
}


def wrap_target(regressor, log=True):
    if log:
        return TransformedTargetRegressor(
            regressor=regressor,
            func=np.log,
            inverse_func=np.exp,
        )

    return TransformedTargetRegressor(
        regressor=regressor,
    )


def cv_folds_table(model, X, y):
    out = cross_validate(
        model,
        X,
        y,
        cv=make_cv(),
        scoring=USD_SCORERS,
        error_score="raise",
    )

    table = {}

    for name in USD_SCORERS:
        arr = np.asarray(out[f"test_{name}"], dtype=float)

        if name != "r2":
            arr = -arr

        table[name] = {
            "per_fold": arr.tolist(),
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
        }

    return table


def feature_ablation(model, X, y):
    results = {}

    for mode in FEATURE_MODES:
        candidate = clone(model)

        candidate.set_params(**{FEATURE_MODE_PARAM: mode})

        results[mode] = cv_folds_table(
            candidate,
            X,
            y,
        )

    return results


def holdout_metrics(y_true, y_pred):
    m = metrics(y_true, y_pred)

    return {
        "test_mae": m["mae"],
        "test_rmse": m["rmse"],
        "test_r2": m["r2"],
        "test_mape_pct": m["mape_pct"],
        "test_rmsle": m["rmsle"],
    }


def library_versions(include_lightgbm=False):
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }

    if include_lightgbm:
        import lightgbm

        versions["lightgbm"] = lightgbm.__version__

    return versions


def save_json(filename, payload):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / filename

    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(f"saved: {path.relative_to(ROOT)}", flush=True)


def save_csv(df, filename):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / filename

    df.to_csv(path, index=False)

    print(f"saved: {path.relative_to(ROOT)}", flush=True)


def save_fig(fig, name):
    import matplotlib.pyplot as plt

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    path = FIGURES_DIR / name

    fig.savefig(path, dpi=150)
    plt.close(fig)

    print(f"saved: {path.relative_to(ROOT)}", flush=True)
