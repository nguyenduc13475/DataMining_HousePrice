"""Six-feature Ridge regression with split conformal prediction."""

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from src.evaluation import metrics
from src.preprocessing import make_linear_preprocessor
from src.protocol import holdout_indices, make_cv
from src.training import common

NUM = [
    "gr_liv_area",
    "overall_qual",
    "bedroom_abvgr",
    "full_bath",
    "year_built",
]

CAT = ["neighborhood"]

FEATURES = NUM + CAT

CAL_SIZE = 0.2
CAL_SEED = 2026

MIS_COVERAGE = 0.05

ALPHAS = np.logspace(-3, 6, 28).tolist()

ALPHA_PARAM = "regressor__ridge__alpha"


def radius(residuals, alpha=MIS_COVERAGE):
    """Compute the finite-sample conformal residual quantile."""

    r = np.asarray(residuals, dtype=float)

    if (
        r.ndim != 1
        or len(r) == 0
        or not np.isfinite(r).all()
        or (r < 0).any()
        or not 0 < alpha < 1
    ):
        raise ValueError("Invalid calibration scores or alpha.")

    n = len(r)

    k = math.ceil((n + 1) * (1 - alpha))

    if k > n:
        raise ValueError("Too few calibration samples for the requested coverage.")

    return float(np.partition(r, k - 1)[k - 1])


def bounds(pred, q):
    """Construct prediction intervals for nonnegative sale prices."""

    pred = np.asarray(
        pred,
        dtype=float,
    )

    lower = np.maximum(
        0.0,
        pred - q,
    )

    upper = pred + q

    return lower, upper


def make_demo_model(alpha=1.0):
    """Build the dedicated six-feature log-target Ridge pipeline."""

    pipe = Pipeline(
        [
            (
                "pre",
                make_linear_preprocessor(mode="none"),
            ),
            (
                "ridge",
                Ridge(alpha=alpha),
            ),
        ]
    )

    return common.wrap_target(
        pipe,
        log=True,
    )


def fit_demo(X, y):
    """Tune, fit, calibrate and evaluate the quick-prediction model."""

    # Split into development and holdout.

    dev, test = holdout_indices(len(y))

    # Split development into proper training and calibration.
    # Calibration is excluded from fitting and hyperparameter selection.

    fit, cal = train_test_split(
        dev,
        test_size=CAL_SIZE,
        random_state=CAL_SEED,
    )

    X_fit = X.iloc[fit][FEATURES]
    y_fit = y.iloc[fit]

    X_cal = X.iloc[cal][FEATURES]
    y_cal = y.iloc[cal]

    X_test = X.iloc[test][FEATURES]
    y_test = y.iloc[test]

    # Hyperparameter selection on proper training only.

    search = GridSearchCV(
        estimator=make_demo_model(),
        param_grid={
            ALPHA_PARAM: ALPHAS,
        },
        scoring=common.USD_SCORERS["mae"],
        cv=make_cv(),
        n_jobs=1,
        refit=True,
        return_train_score=False,
        error_score="raise",
    )

    search.fit(
        X_fit,
        y_fit,
    )

    # best_estimator_ has already been refitted on all proper
    # training samples because refit=True.

    model = search.best_estimator_

    # Split conformal calibration.
    # Both predictions and residuals are on the original USD scale.

    cal_pred = np.asarray(
        model.predict(X_cal),
        dtype=float,
    )

    cal_truth = y_cal.to_numpy(
        dtype=float,
    )

    residuals = np.abs(cal_truth - cal_pred)

    q = radius(
        residuals,
        alpha=MIS_COVERAGE,
    )

    # Holdout evaluation.
    # Do not refit the model after calibration.

    pred = np.asarray(
        model.predict(X_test),
        dtype=float,
    )

    truth = y_test.to_numpy(
        dtype=float,
    )

    lo, hi = bounds(
        pred,
        q,
    )

    covered = (truth >= lo) & (truth <= hi)

    widths = hi - lo

    # Collect regression metrics and interval diagnostics.

    selected_alpha = float(search.best_params_[ALPHA_PARAM])

    info = {
        **metrics(truth, pred),
        "coverage": float(covered.mean()),
        "nominal_coverage": (1.0 - MIS_COVERAGE),
        "miscoverage": MIS_COVERAGE,
        "mean_width": float(widths.mean()),
        "median_width": float(np.median(widths)),
        "q": q,
        "alpha": selected_alpha,
        "alpha_at_search_boundary": (selected_alpha in (ALPHAS[0], ALPHAS[-1])),
        "target_transform": "log",
        "features": FEATURES.copy(),
        "n_features": len(FEATURES),
        "n_fit": len(fit),
        "n_cal": len(cal),
        "n_test": len(test),
        "n_covered": int(covered.sum()),
        "n_not_covered": int((~covered).sum()),
        "calibration_mae": float(residuals.mean()),
        "calibration_seed": CAL_SEED,
        "cv_mae": float(-search.best_score_),
    }

    return (
        model,
        info,
        X_fit.copy(),
    )


def explain(model, values):
    """Return additive feature contributions on the log-price scale."""

    pipe = model.regressor_

    preprocessor = pipe.named_steps["pre"]

    column_transformer = preprocessor.named_steps["pre"]

    ridge = pipe.named_steps["ridge"]

    z = preprocessor.transform(values[FEATURES])[0]

    names = column_transformer.get_feature_names_out()

    contributions = z * ridge.coef_

    return pd.DataFrame(
        {
            "Feature": names,
            "Contribution": contributions,
        }
    )
