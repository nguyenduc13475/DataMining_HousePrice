"""Tune Ridge on development data and evaluate the selected model."""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing import make_linear_preprocessor
from src.protocol import CV_SEED, make_cv
from src.training import common

ALPHAS = np.logspace(-3, 6, 28).tolist()

ALPHA_PARAM = "regressor__estimator__alpha"


def make_model(alpha=1.0, log=True, mode="none"):
    pipe = Pipeline(
        [
            ("preprocess", make_linear_preprocessor(mode=mode)),
            ("estimator", Ridge(alpha=alpha)),
        ]
    )

    return common.wrap_target(pipe, log=log)


def search(X, y, log):
    tag = "log" if log else "identity"

    grid = GridSearchCV(
        estimator=make_model(log=log),
        param_grid={
            ALPHA_PARAM: ALPHAS,
            common.FEATURE_MODE_PARAM: list(common.FEATURE_MODES),
        },
        cv=make_cv(),
        scoring=common.USD_SCORERS["mae"],
        n_jobs=-1,
        refit=False,
        return_train_score=False,
        error_score="raise",
    )

    print(f"Searching Ridge: {tag}", flush=True)

    start = time.perf_counter()
    grid.fit(X, y)
    elapsed = time.perf_counter() - start

    frame = pd.DataFrame(grid.cv_results_)

    frame["cv_mae"] = -frame["mean_test_score"]
    frame["cv_mae_std"] = frame["std_test_score"]

    frame["target_transform"] = tag

    frame = frame.sort_values(
        "rank_test_score",
        kind="stable",
    ).reset_index(drop=True)

    common.save_csv(
        frame,
        f"ridge_cv_{tag}.csv",
    )

    return frame, elapsed


def main():
    start = time.perf_counter()

    Xd, yd, Xt, yt = common.load_dev_test()

    # Hyperparameter and feature-mode search

    log_results, t_log = search(Xd, yd, log=True)
    identity_results, t_id = search(Xd, yd, log=False)

    search_results = pd.concat(
        [log_results, identity_results],
        ignore_index=True,
    )

    best = search_results.loc[search_results["cv_mae"].idxmin()]

    alpha = float(best[f"param_{ALPHA_PARAM}"])

    mode = str(best[f"param_{common.FEATURE_MODE_PARAM}"])

    target_transform = str(best["target_transform"])
    use_log = target_transform == "log"

    model = make_model(
        alpha=alpha,
        log=use_log,
        mode=mode,
    )

    best_params = {
        "alpha": alpha,
        "feature_mode": mode,
        "target_transform": target_transform,
    }

    print("Selected:", best_params, flush=True)

    # Best tuned configuration for each target/feature combination

    tuned_comparison = []

    for target in ("log", "identity"):
        for feature_mode in common.FEATURE_MODES:
            subset = search_results[
                (search_results["target_transform"] == target)
                & (search_results[f"param_{common.FEATURE_MODE_PARAM}"] == feature_mode)
            ]

            row = subset.loc[subset["cv_mae"].idxmin()]

            tuned_comparison.append(
                {
                    "target_transform": target,
                    "feature_mode": feature_mode,
                    "alpha": float(row[f"param_{ALPHA_PARAM}"]),
                    "cv_mae": float(row["cv_mae"]),
                    "alpha_at_search_boundary": bool(
                        row[f"param_{ALPHA_PARAM}"] in (ALPHAS[0], ALPHAS[-1])
                    ),
                }
            )

    # Controlled feature-engineering ablation

    t0 = time.perf_counter()

    ablation = common.feature_ablation(
        model,
        Xd,
        yd,
    )

    cv = ablation[mode]

    feature_ablation_seconds = time.perf_counter() - t0

    # Controlled target-transformation ablation

    t0 = time.perf_counter()

    alternative_model = make_model(
        alpha=alpha,
        log=not use_log,
        mode=mode,
    )

    alternative_cv = common.cv_folds_table(
        alternative_model,
        Xd,
        yd,
    )

    target_ablation = {
        "alpha": alpha,
        "feature_mode": mode,
        "log": cv if use_log else alternative_cv,
        "identity": alternative_cv if use_log else cv,
    }

    target_ablation_seconds = time.perf_counter() - t0

    # Final fit on the entire development set

    t0 = time.perf_counter()

    model.fit(Xd, yd)

    fit_seconds = time.perf_counter() - t0

    train_pred = model.predict(Xd)

    train_mae = common.metrics(
        yd,
        train_pred,
    )["mae"]

    # Holdout evaluation

    pred = np.asarray(
        model.predict(Xt),
        dtype=float,
    )

    test = common.holdout_metrics(
        yt,
        pred,
    )

    # Fitted preprocessing and coefficient inspection

    fitted_pipe = model.regressor_

    fitted_preprocessor = fitted_pipe.named_steps["preprocess"]

    feature_builder = fitted_preprocessor.named_steps["feature_builder"]

    column_transformer = fitted_preprocessor.named_steps["pre"]

    names = column_transformer.get_feature_names_out()

    ridge = fitted_pipe.named_steps["estimator"]
    coefs = ridge.coef_

    top = np.argsort(-np.abs(coefs))[:20]

    n_features_before_encoding = feature_builder.transform(Xd.iloc[:1]).shape[1]

    n_features_after_encoding = len(names)

    # Save experiment results

    payload = {
        "model": "Ridge Regression (scikit-learn)",
        "preprocessing": (
            "Row-wise FeatureBuilder; numeric median imputation "
            "with missing indicators and StandardScaler; "
            "categorical Unknown fill and OneHotEncoder. "
            "Fitted independently within each CV fold."
        ),
        "feature_counts": {
            "raw": Xd.shape[1],
            "before_encoding": n_features_before_encoding,
            "after_encoding": n_features_after_encoding,
        },
        "selection_policy": (
            "Select the combination of alpha, feature mode and "
            "target transformation with the lowest mean "
            "development CV MAE in USD."
        ),
        "search_space": {
            "alpha": ALPHAS,
            "feature_mode": list(common.FEATURE_MODES),
            "target_transform": ["log", "identity"],
            "scoring": common.USD_SCORERS["mae"],
        },
        "tuning": {
            "method": "GridSearchCV",
            "cv": common.CV_DESC,
            "seed_cv": CV_SEED,
            "n_configurations": len(search_results),
        },
        "best_params": best_params,
        "tuned_comparison": tuned_comparison,
        "cv_mae": {
            "mean": cv["mae"]["mean"],
            "std": cv["mae"]["std"],
        },
        "cv_table": cv,
        "feature_ablation": {
            "alpha": alpha,
            "target_transform": target_transform,
            "results": ablation,
        },
        "target_transform_ablation": target_ablation,
        "train_vs_cv_gap": {
            "dev_train_mae_after_refit": train_mae,
            "cv_mae_mean": cv["mae"]["mean"],
        },
        "coefficient_target_scale": ("natural_log_usd" if use_log else "usd"),
        "intercept": float(ridge.intercept_),
        "top_coefficients_by_absolute_value": [
            {
                "feature": str(names[i]),
                "coefficient": float(coefs[i]),
            }
            for i in top
        ],
        "n_dev": len(yd),
        "n_test": len(yt),
        **test,
        "runtime_seconds": {
            "log_grid": t_log,
            "identity_grid": t_id,
            "feature_ablation": feature_ablation_seconds,
            "target_ablation": target_ablation_seconds,
            "final_fit": fit_seconds,
            "total": time.perf_counter() - start,
        },
        "library_versions": common.library_versions(),
        "limitations": [
            "Linear additive predictor in the transformed feature space.",
            "Nonlinear relationships depend on explicit feature engineering "
            "and the selected target transformation.",
            "Correlated predictors and rare categories limit coefficient "
            "interpretability.",
            "Selected CV performance can be optimistic due to model selection.",
            "Controlled ablations are conditional on the selected configuration.",
            "Historical Ames transactions do not establish current "
            "Vietnamese property values.",
        ],
    }

    common.save_json(
        "ridge_metrics.json",
        payload,
    )

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        model_dir / "ridge_model.joblib",
        compress=3,
    )

    print(
        json.dumps(
            {
                k: payload[k]
                for k in [
                    "best_params",
                    "feature_counts",
                    "cv_mae",
                    "test_mae",
                    "test_rmse",
                    "test_r2",
                    "test_mape_pct",
                    "test_rmsle",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
