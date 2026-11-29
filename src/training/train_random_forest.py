"""Tune Random Forest on development data and evaluate the selected model."""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing import make_tree_preprocessor
from src.protocol import CV_FOLDS, CV_SEED, make_cv
from src.training import common

# Search space for one-hot encoded predictors.

SPACE = {
    "n_estimators": [200, 400, 600],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": [0.1, 0.3, 0.5, 0.8, 1.0],
    "max_samples": [0.7, 0.85, None],
}

N_ITER = 20
N_JOBS = -1

ESTIMATOR_PREFIX = "regressor__estimator__"

PARAM_SPACE = {f"{ESTIMATOR_PREFIX}{name}": values for name, values in SPACE.items()}


def make_model(log=True, mode="none", **params):
    pipe = Pipeline(
        [
            (
                "preprocess",
                make_tree_preprocessor(mode=mode),
            ),
            (
                "estimator",
                RandomForestRegressor(
                    criterion="squared_error",
                    bootstrap=True,
                    random_state=common.SEED_ESTIMATOR,
                    n_jobs=1,
                    **params,
                ),
            ),
        ]
    )

    return common.wrap_target(pipe, log=log)


def search(X, y, log, mode):
    tag = "log" if log else "identity"

    # The same search seed ensures identical sampled hyperparameter
    # configurations across feature modes and target transformations.

    grid = RandomizedSearchCV(
        estimator=make_model(log=log, mode=mode),
        param_distributions=PARAM_SPACE,
        n_iter=N_ITER,
        cv=make_cv(),
        scoring=common.USD_SCORERS["mae"],
        random_state=common.SEED_SEARCH,
        n_jobs=N_JOBS,
        refit=False,
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )

    print(
        f"Searching Random Forest: {tag}, mode={mode}",
        flush=True,
    )

    start = time.perf_counter()

    grid.fit(X, y)

    elapsed = time.perf_counter() - start

    frame = pd.DataFrame(grid.cv_results_)

    frame["cv_mae"] = -frame["mean_test_score"]

    fold_columns = [f"split{i}_test_score" for i in range(CV_FOLDS)]

    frame["cv_mae_std"] = frame[fold_columns].std(
        axis=1,
        ddof=1,
    )

    frame["target_transform"] = tag
    frame["feature_mode"] = mode

    return frame, elapsed


def extract_params(row):
    # Read the original parameter dictionary instead of individual
    # DataFrame columns, preserving None and integer-valued parameters.

    params = {
        key.removeprefix(ESTIMATOR_PREFIX): value
        for key, value in row["params"].items()
    }

    return params


def main():
    start = time.perf_counter()

    Xd, yd, Xt, yt = common.load_dev_test()

    # Hyperparameter, feature-mode and target-transformation search

    frames = []
    search_times = {}

    for target in ("log", "identity"):
        for mode in common.FEATURE_MODES:
            frame, elapsed = search(
                Xd,
                yd,
                log=(target == "log"),
                mode=mode,
            )

            frames.append(frame)

            search_times[f"{target}_{mode}"] = elapsed

    search_results = pd.concat(
        frames,
        ignore_index=True,
    )

    search_results["global_rank"] = (
        search_results["cv_mae"].rank(method="min", ascending=True).astype(int)
    )

    search_results = search_results.sort_values(
        "global_rank",
        kind="stable",
    ).reset_index(drop=True)

    common.save_csv(
        search_results,
        "random_forest_cv_results.csv",
    )

    # Select the best configuration across all experiments

    best = search_results.loc[search_results["cv_mae"].idxmin()]

    params = extract_params(best)

    mode = str(best["feature_mode"])

    target_transform = str(best["target_transform"])

    use_log = target_transform == "log"

    best_params = {
        **params,
        "feature_mode": mode,
        "target_transform": target_transform,
    }

    model = make_model(
        log=use_log,
        mode=mode,
        **params,
    )

    print("Selected:", best_params, flush=True)

    # Best tuned configuration for each target/feature combination

    tuned_comparison = []

    for target in ("log", "identity"):
        for feature_mode in common.FEATURE_MODES:
            subset = search_results[
                (search_results["target_transform"] == target)
                & (search_results["feature_mode"] == feature_mode)
            ]

            row = subset.loc[subset["cv_mae"].idxmin()]

            tuned_comparison.append(
                {
                    "target_transform": target,
                    "feature_mode": feature_mode,
                    **extract_params(row),
                    "cv_mae": float(row["cv_mae"]),
                    "cv_mae_std": float(row["cv_mae_std"]),
                }
            )

    # Controlled feature-engineering ablation.
    # Hold forest hyperparameters and target transformation fixed.

    t0 = time.perf_counter()

    ablation = common.feature_ablation(
        model,
        Xd,
        yd,
    )

    cv = ablation[mode]

    feature_ablation_seconds = time.perf_counter() - t0

    # Controlled target-transformation ablation.
    # Hold forest hyperparameters and feature mode fixed.
    # Tree structures are learned independently on each target scale.

    t0 = time.perf_counter()

    alternative_model = make_model(
        log=not use_log,
        mode=mode,
        **params,
    )

    alternative_cv = common.cv_folds_table(
        alternative_model,
        Xd,
        yd,
    )

    target_ablation = {
        "estimator_params": params,
        "feature_mode": mode,
        "log": cv if use_log else alternative_cv,
        "identity": alternative_cv if use_log else cv,
    }

    target_ablation_seconds = time.perf_counter() - t0

    # Final fit on the entire development set.
    # Outer CV parallelism is no longer needed, so parallelize trees.

    model.set_params(
        **{
            f"{ESTIMATOR_PREFIX}n_jobs": N_JOBS,
        }
    )

    t0 = time.perf_counter()

    model.fit(Xd, yd)

    fit_seconds = time.perf_counter() - t0

    train_pred = model.predict(Xd)

    train_mae = common.metrics(
        yd,
        train_pred,
    )["mae"]

    # Inspect fitted preprocessing and Random Forest

    fitted_pipe = model.regressor_

    fitted_preprocessor = fitted_pipe.named_steps["preprocess"]

    feature_builder = fitted_preprocessor.named_steps["feature_builder"]

    column_transformer = fitted_preprocessor.named_steps["pre"]

    names = column_transformer.get_feature_names_out()

    forest = fitted_pipe.named_steps["estimator"]

    n_features_before_encoding = feature_builder.transform(Xd.iloc[:1]).shape[1]

    n_features_after_encoding = len(names)

    # Impurity-based feature importance

    importances = np.asarray(
        forest.feature_importances_,
        dtype=float,
    )

    top = np.argsort(-importances)[:20]

    feature_importance = [
        {
            "feature": str(names[i]),
            "importance": float(importances[i]),
        }
        for i in top
    ]

    # Inspect the actual structures of the fitted trees

    tree_depths = np.asarray(
        [tree.get_depth() for tree in forest.estimators_],
        dtype=int,
    )

    tree_leaves = np.asarray(
        [tree.get_n_leaves() for tree in forest.estimators_],
        dtype=int,
    )

    forest_structure = {
        "n_trees": len(forest.estimators_),
        "tree_depth": {
            "min": int(tree_depths.min()),
            "mean": float(tree_depths.mean()),
            "max": int(tree_depths.max()),
        },
        "leaf_count": {
            "min": int(tree_leaves.min()),
            "mean": float(tree_leaves.mean()),
            "max": int(tree_leaves.max()),
        },
    }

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
        "model": "Random Forest Regressor (scikit-learn)",
        "preprocessing": (
            "Row-wise FeatureBuilder; numeric median imputation "
            "with missing indicators; categorical Unknown fill "
            "and OneHotEncoder. No numeric scaling. "
            "Fitted independently within each CV fold."
        ),
        "feature_counts": {
            "raw": Xd.shape[1],
            "before_encoding": n_features_before_encoding,
            "after_encoding": n_features_after_encoding,
        },
        "selection_policy": (
            "Select the combination of forest hyperparameters, "
            "feature mode and target transformation with the "
            "lowest mean development CV MAE in USD. "
            "Identical randomly sampled hyperparameter "
            "configurations are evaluated for every target "
            "and feature-mode combination."
        ),
        "search_space": {
            **SPACE,
            "feature_mode": list(common.FEATURE_MODES),
            "target_transform": ["log", "identity"],
            "criterion": "squared_error",
            "bootstrap": True,
            "scoring": common.USD_SCORERS["mae"],
        },
        "n_iter": N_ITER,
        "tuning": {
            "method": "RandomizedSearchCV",
            "cv": common.CV_DESC,
            "seed_cv": CV_SEED,
            "seed_search": common.SEED_SEARCH,
            "seed_estimator": common.SEED_ESTIMATOR,
            "n_iter_per_combination": N_ITER,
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
            "estimator_params": params,
            "target_transform": target_transform,
            "results": ablation,
        },
        "target_transform_ablation": target_ablation,
        "train_vs_cv_gap": {
            "dev_train_mae_after_refit": train_mae,
            "cv_mae_mean": cv["mae"]["mean"],
        },
        "feature_importance_type": (
            "Mean decrease in impurity on the selected target scale"
        ),
        "feature_importance_top20": feature_importance,
        "forest_structure": forest_structure,
        "n_dev": len(yd),
        "n_test": len(yt),
        **test,
        "runtime_seconds": {
            "search_by_combination": search_times,
            "randomized_search": float(sum(search_times.values())),
            "feature_ablation": feature_ablation_seconds,
            "target_ablation": target_ablation_seconds,
            "final_fit": fit_seconds,
            "total": time.perf_counter() - start,
        },
        "library_versions": common.library_versions(),
        "limitations": [
            "Randomized search evaluates only a subset of "
            "the full hyperparameter space.",
            "One-hot encoding increases the dimensionality of the predictor space.",
            "One-hot encoding represents individual categories "
            "rather than native categorical subset splits.",
            "A fixed max_features fraction can correspond to "
            "different numbers of encoded predictors across "
            "feature modes.",
            "Impurity-based importance can favor continuous "
            "predictors and predictors with many split candidates.",
            "Correlated predictors can distribute importance among multiple features.",
            "Feature importance describes individual encoded "
            "columns and is not a measure of causal influence.",
            "Logarithmic target transformation changes the "
            "squared-error split criterion and leaf predictions.",
            "Selected CV performance can be optimistic due to model selection.",
            "Controlled ablations are conditional on the selected configuration.",
            "Random Forest predictions are constrained by "
            "the range of observed training targets and "
            "cannot naturally extrapolate beyond it.",
            "Historical Ames transactions do not establish "
            "current Vietnamese property values.",
        ],
    }

    common.save_json(
        "random_forest_metrics.json",
        payload,
    )

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        model,
        model_dir / "random_forest_model.joblib",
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
                    "forest_structure",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
