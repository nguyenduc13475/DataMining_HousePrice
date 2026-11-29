"""Tune ElasticNet on development data and evaluate the selected model."""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing import make_linear_preprocessor
from src.protocol import CV_FOLDS, CV_SEED, make_cv
from src.training import common

# ElasticNet combines L1 and L2 regularization.
# Target transformations affect the appropriate regularization scale.

ALPHAS_LOG = np.logspace(-3, 0, 10).tolist()
ALPHAS_ID = np.logspace(0, 5, 16).tolist()

L1_RATIOS = [0.1, 0.25, 0.5, 0.75, 0.9]

MAX_ITER = 20000
TOL = 1e-4
N_JOBS = -1

ALPHA_PARAM = "regressor__estimator__alpha"
L1_RATIO_PARAM = "regressor__estimator__l1_ratio"


def make_model(
    alpha=1.0,
    l1_ratio=0.5,
    log=True,
    mode="none",
    max_iter=MAX_ITER,
):
    pipe = Pipeline(
        [
            (
                "preprocess",
                make_linear_preprocessor(mode=mode),
            ),
            (
                "estimator",
                ElasticNet(
                    alpha=alpha,
                    l1_ratio=l1_ratio,
                    max_iter=max_iter,
                    tol=TOL,
                    selection="random",
                    random_state=common.SEED_ESTIMATOR,
                ),
            ),
        ]
    )

    return common.wrap_target(pipe, log=log)


def search(X, y, log):
    tag = "log" if log else "identity"
    alphas = ALPHAS_LOG if log else ALPHAS_ID

    grid = GridSearchCV(
        estimator=make_model(log=log),
        param_grid={
            ALPHA_PARAM: alphas,
            L1_RATIO_PARAM: L1_RATIOS,
            common.FEATURE_MODE_PARAM: list(common.FEATURE_MODES),
        },
        cv=make_cv(),
        scoring=common.USD_SCORERS["mae"],
        n_jobs=N_JOBS,
        refit=False,
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )

    print(f"Searching ElasticNet: {tag}", flush=True)

    start = time.perf_counter()

    grid.fit(X, y)

    elapsed = time.perf_counter() - start

    frame = pd.DataFrame(grid.cv_results_)

    frame["cv_mae"] = -frame["mean_test_score"]

    # Match the sample standard deviation used in common.cv_folds_table.

    fold_columns = [f"split{i}_test_score" for i in range(CV_FOLDS)]

    frame["cv_mae_std"] = frame[fold_columns].std(
        axis=1,
        ddof=1,
    )

    frame["target_transform"] = tag

    frame = frame.sort_values(
        "rank_test_score",
        kind="stable",
    ).reset_index(drop=True)

    common.save_csv(
        frame,
        f"elasticnet_cv_{tag}.csv",
    )

    return frame, elapsed


def extract_params(row):
    return {
        "alpha": float(row[f"param_{ALPHA_PARAM}"]),
        "l1_ratio": float(row[f"param_{L1_RATIO_PARAM}"]),
        "feature_mode": str(row[f"param_{common.FEATURE_MODE_PARAM}"]),
        "target_transform": str(row["target_transform"]),
    }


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

    selected = extract_params(best)

    alpha = selected["alpha"]
    l1_ratio = selected["l1_ratio"]
    mode = selected["feature_mode"]
    target_transform = selected["target_transform"]

    use_log = target_transform == "log"

    model = make_model(
        alpha=alpha,
        l1_ratio=l1_ratio,
        log=use_log,
        mode=mode,
    )

    best_params = {
        **selected,
        "max_iter": MAX_ITER,
    }

    print("Selected:", best_params, flush=True)

    # Best tuned configuration for each target/feature combination

    tuned_comparison = []

    for target in ("log", "identity"):
        alphas = ALPHAS_LOG if target == "log" else ALPHAS_ID

        for feature_mode in common.FEATURE_MODES:
            subset = search_results[
                (search_results["target_transform"] == target)
                & (search_results[f"param_{common.FEATURE_MODE_PARAM}"] == feature_mode)
            ]

            row = subset.loc[subset["cv_mae"].idxmin()]

            params = extract_params(row)

            tuned_comparison.append(
                {
                    **params,
                    "cv_mae": float(row["cv_mae"]),
                    "cv_mae_std": float(row["cv_mae_std"]),
                    "alpha_at_search_boundary": (
                        params["alpha"] in (alphas[0], alphas[-1])
                    ),
                    "l1_ratio_at_search_boundary": (
                        params["l1_ratio"] in (L1_RATIOS[0], L1_RATIOS[-1])
                    ),
                }
            )

    selected_alphas = ALPHAS_LOG if use_log else ALPHAS_ID

    if alpha in (selected_alphas[0], selected_alphas[-1]):
        print(
            "WARNING: selected alpha is at the search boundary.",
            flush=True,
        )

    # Controlled feature-engineering ablation.
    # Keep alpha, l1_ratio and target transformation fixed.

    t0 = time.perf_counter()

    ablation = common.feature_ablation(
        model,
        Xd,
        yd,
    )

    cv = ablation[mode]

    feature_ablation_seconds = time.perf_counter() - t0

    # Target-transformation comparison.
    # Keep feature mode fixed, but tune alpha and l1_ratio
    # separately for each target scale.

    t0 = time.perf_counter()

    target_ablation = {
        "feature_mode": mode,
        "comparison_type": (
            "Target-specific regularization tuning with fixed feature mode."
        ),
    }

    for target in ("log", "identity"):
        subset = search_results[
            (search_results["target_transform"] == target)
            & (search_results[f"param_{common.FEATURE_MODE_PARAM}"] == mode)
        ]

        row = subset.loc[subset["cv_mae"].idxmin()]

        params = extract_params(row)

        if target == target_transform:
            target_cv = cv
        else:
            alternative_model = make_model(
                alpha=params["alpha"],
                l1_ratio=params["l1_ratio"],
                log=(target == "log"),
                mode=mode,
            )

            target_cv = common.cv_folds_table(
                alternative_model,
                Xd,
                yd,
            )

        target_ablation[target] = {
            "alpha": params["alpha"],
            "l1_ratio": params["l1_ratio"],
            "cv_table": target_cv,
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

    # Fitted preprocessing and coefficient inspection

    fitted_pipe = model.regressor_

    fitted_preprocessor = fitted_pipe.named_steps["preprocess"]

    feature_builder = fitted_preprocessor.named_steps["feature_builder"]

    column_transformer = fitted_preprocessor.named_steps["pre"]

    names = column_transformer.get_feature_names_out()

    elasticnet = fitted_pipe.named_steps["estimator"]

    coefs = np.asarray(
        elasticnet.coef_,
        dtype=float,
    )

    n_features_before_encoding = feature_builder.transform(Xd.iloc[:1]).shape[1]

    n_features_after_encoding = len(names)

    # Exact zero coefficients generated by L1 regularization

    nonzero_indices = np.flatnonzero(coefs != 0.0)

    n_nonzero = len(nonzero_indices)
    n_zero = len(coefs) - n_nonzero

    top = nonzero_indices[np.argsort(-np.abs(coefs[nonzero_indices]))[:20]]

    # Convergence diagnostics for the final fitted estimator

    n_iter = int(elasticnet.n_iter_)
    dual_gap = float(elasticnet.dual_gap_)

    reached_max_iter = n_iter >= MAX_ITER

    if reached_max_iter:
        print(
            "WARNING: final ElasticNet reached max_iter. "
            "Inspect convergence before accepting the results.",
            flush=True,
        )

    # Holdout evaluation

    pred = np.asarray(
        model.predict(Xt),
        dtype=float,
    )

    test = common.holdout_metrics(
        yt,
        pred,
    )

    # Save experiment results

    payload = {
        "model": "ElasticNet Regression (scikit-learn)",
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
            "Select the combination of alpha, l1_ratio, "
            "feature mode and target transformation with "
            "the lowest mean development CV MAE in USD. "
            "Only strictly mixed ElasticNet configurations "
            "are considered."
        ),
        "search_space": {
            "alpha_log": ALPHAS_LOG,
            "alpha_identity": ALPHAS_ID,
            "l1_ratio": L1_RATIOS,
            "feature_mode": list(common.FEATURE_MODES),
            "target_transform": ["log", "identity"],
            "max_iter": MAX_ITER,
            "tol": TOL,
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
            "l1_ratio": l1_ratio,
            "target_transform": target_transform,
            "results": ablation,
        },
        "target_transform_ablation": target_ablation,
        "train_vs_cv_gap": {
            "dev_train_mae_after_refit": train_mae,
            "cv_mae_mean": cv["mae"]["mean"],
        },
        "coefficient_target_scale": ("natural_log_usd" if use_log else "usd"),
        "intercept": float(elasticnet.intercept_),
        "coefficients": {
            "nonzero": n_nonzero,
            "zero": n_zero,
            "total": len(coefs),
            "sparsity": float(n_zero / len(coefs)),
            "top15_by_abs": [
                {
                    "feature": str(names[i]),
                    "coefficient": float(coefs[i]),
                }
                for i in top[:15]
            ],
        },
        "top_coefficients_by_absolute_value": [
            {
                "feature": str(names[i]),
                "coefficient": float(coefs[i]),
            }
            for i in top
        ],
        "convergence": {
            "max_iter": MAX_ITER,
            "tol": TOL,
            "n_iter_final_fit": n_iter,
            "dual_gap_final_fit": dual_gap,
            "reached_max_iter": reached_max_iter,
        },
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
            "Nonlinear relationships depend on explicit feature "
            "engineering and the selected target transformation.",
            "Correlated predictors can make individual coefficient "
            "interpretation and feature selection unstable.",
            "Exact zero coefficients describe sparsity in the encoded "
            "feature space, not necessarily removal of entire raw variables.",
            "Numeric and one-hot coefficients have different scaling "
            "conventions and should not be treated as directly comparable "
            "measures of causal importance.",
            "Selected CV performance can be optimistic due to model selection.",
            "Controlled feature ablations are conditional on the "
            "selected configuration.",
            "Target transformation comparison includes target-specific "
            "regularization tuning and does not isolate transformation alone.",
            "Convergence diagnostics describe the final fit only.",
            "Historical Ames transactions do not establish current "
            "Vietnamese property values.",
        ],
    }

    common.save_json(
        "elasticnet_metrics.json",
        payload,
    )

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        model_dir / "elasticnet_model.joblib",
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
                    "convergence",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
