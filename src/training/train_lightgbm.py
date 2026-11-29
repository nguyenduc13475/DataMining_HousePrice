"""Tune LightGBM on development data and evaluate the selected model."""

import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing import make_lightgbm_preprocessor
from src.protocol import CV_FOLDS, CV_SEED, make_cv
from src.training import common

# Search space for a relatively small tabular dataset.
# Control model complexity through leaf count, minimum leaf size,
# shrinkage, row sampling, feature sampling and L2 regularization.

SPACE = {
    "n_estimators": [200, 400, 600, 800, 1000],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [5, 10, 20, 40],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "subsample": [0.7, 0.85, 1.0],
    "reg_lambda": [0.0, 0.1, 1.0, 5.0, 10.0],
}

N_ITER = 40
N_JOBS = -1

ESTIMATOR_PREFIX = "regressor__estimator__"

PARAM_SPACE = {f"{ESTIMATOR_PREFIX}{name}": values for name, values in SPACE.items()}


def make_model(log=True, mode="none", **params):
    estimator_params = {
        "objective": "regression",
        "boosting_type": "gbdt",
        "max_depth": -1,
        "subsample_freq": 1,
        "random_state": common.SEED_ESTIMATOR,
        "verbosity": -1,
        "n_jobs": 1,
        "deterministic": True,
        "force_col_wise": True,
    }

    estimator_params.update(params)

    pipe = Pipeline(
        [
            (
                "preprocess",
                make_lightgbm_preprocessor(mode=mode),
            ),
            (
                "estimator",
                LGBMRegressor(**estimator_params),
            ),
        ]
    )

    return common.wrap_target(pipe, log=log)


def search(X, y, log, mode):
    tag = "log" if log else "identity"

    # Reuse the same search seed for every target/feature combination,
    # ensuring identical sampled hyperparameter configurations.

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
        f"Searching LightGBM: {tag}, mode={mode}",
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
    return {
        key.removeprefix(ESTIMATOR_PREFIX): value
        for key, value in row["params"].items()
    }


def summarize_group_errors(diag, column, min_samples=1):
    grouped = diag.groupby(
        column,
        observed=True,
    ).agg(
        n=("abs_err", "size"),
        mae=("abs_err", "mean"),
    )

    grouped = grouped[grouped["n"] >= min_samples]

    return {
        str(key): {
            "n": int(row["n"]),
            "mae": float(row["mae"]),
        }
        for key, row in grouped.iterrows()
    }


def save_importance_figure(importance):
    rows = importance[::-1]

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.barh(
        [row["feature"] for row in rows],
        [row["gain_pct"] for row in rows],
        color="tab:green",
    )

    ax.set(
        xlabel="Gain importance (% of total gain)",
        ylabel="",
        title="LightGBM feature importance",
    )

    ax.grid(
        axis="x",
        alpha=0.2,
    )

    fig.tight_layout()

    common.save_fig(
        fig,
        "lgbm_importance_gain.png",
    )


def save_generalization_figure(by_neighborhood, by_year):
    neighborhoods = sorted(
        by_neighborhood,
        key=lambda name: by_neighborhood[name]["mae"],
        reverse=True,
    )

    years = sorted(
        by_year,
        key=int,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    axes[0].barh(
        neighborhoods[::-1],
        [by_neighborhood[name]["mae"] for name in neighborhoods[::-1]],
        color="tab:blue",
    )

    axes[0].set(
        xlabel="MAE (USD)",
        ylabel="Neighborhood",
        title="Holdout MAE by neighborhood (n >= 10)",
    )

    axes[1].bar(
        years,
        [by_year[year]["mae"] for year in years],
        color="tab:orange",
    )

    axes[1].set(
        xlabel="Sale year",
        ylabel="MAE (USD)",
        title="Holdout MAE by sale year",
    )

    for ax in axes:
        ax.grid(alpha=0.2)

    fig.tight_layout()

    common.save_fig(
        fig,
        "lgbm_generalization.png",
    )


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
        "lightgbm_cv_results.csv",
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
    # Keep LightGBM hyperparameters and target transformation fixed.

    t0 = time.perf_counter()

    ablation = common.feature_ablation(
        model,
        Xd,
        yd,
    )

    cv = ablation[mode]

    feature_ablation_seconds = time.perf_counter() - t0

    # Controlled target-transformation ablation.
    # Keep feature mode and model hyperparameters fixed.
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

    # Final fit on the entire development set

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

    # Inspect fitted preprocessing and LightGBM

    fitted_pipe = model.regressor_

    fitted_preprocessor = fitted_pipe.named_steps["preprocess"]

    feature_builder = fitted_preprocessor.named_steps["feature_builder"]

    frame_transformer = fitted_preprocessor.named_steps["frame"]

    lightgbm = fitted_pipe.named_steps["estimator"]

    booster = lightgbm.booster_

    names = booster.feature_name()

    n_features_before_encoding = feature_builder.transform(Xd.iloc[:1]).shape[1]

    n_features_after_encoding = len(names)

    n_categorical_features = len(frame_transformer.cats_)

    n_numeric_features = n_features_after_encoding - n_categorical_features

    # Gain-based and split-based feature importance

    gain = np.asarray(
        booster.feature_importance(importance_type="gain"),
        dtype=float,
    )

    splits = np.asarray(
        booster.feature_importance(importance_type="split"),
        dtype=int,
    )

    total_gain = float(gain.sum())

    if total_gain > 0:
        gain_pct = gain / total_gain * 100.0
    else:
        gain_pct = np.zeros_like(gain)

    top = np.argsort(-gain_pct)[:20]

    importance = [
        {
            "feature": str(names[i]),
            "gain_pct": float(gain_pct[i]),
            "splits": int(splits[i]),
        }
        for i in top
    ]

    # Inspect the actual structures of the fitted trees

    tree_info = booster.dump_model()["tree_info"]

    leaf_counts = np.asarray(
        [tree["num_leaves"] for tree in tree_info],
        dtype=int,
    )

    def tree_depth(node):
        if "split_index" not in node:
            return 0

        return 1 + max(
            tree_depth(node["left_child"]),
            tree_depth(node["right_child"]),
        )

    tree_depths = np.asarray(
        [tree_depth(tree["tree_structure"]) for tree in tree_info],
        dtype=int,
    )

    boosting_structure = {
        "requested_n_estimators": int(params["n_estimators"]),
        "actual_n_estimators": len(tree_info),
        "tree_depth": {
            "min": int(tree_depths.min()),
            "mean": float(tree_depths.mean()),
            "max": int(tree_depths.max()),
        },
        "leaf_count": {
            "min": int(leaf_counts.min()),
            "mean": float(leaf_counts.mean()),
            "max": int(leaf_counts.max()),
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

    print(
        "Holdout:",
        {
            key: round(value, 4) if value is not None else None
            for key, value in test.items()
        },
        flush=True,
    )

    # Post-selection descriptive diagnostics.
    # These results do not participate in model selection.

    diag = pd.DataFrame(
        {
            "neighborhood": Xt["neighborhood"].to_numpy(),
            "yr_sold": Xt["yr_sold"].to_numpy(),
            "y": np.asarray(
                yt,
                dtype=float,
            ),
            "p": pred,
        }
    )

    diag["abs_err"] = (diag["y"] - diag["p"]).abs()

    by_neighborhood = summarize_group_errors(
        diag,
        "neighborhood",
        min_samples=10,
    )

    by_year = summarize_group_errors(
        diag,
        "yr_sold",
    )

    save_importance_figure(
        importance,
    )

    save_generalization_figure(
        by_neighborhood,
        by_year,
    )

    # Save experiment results

    payload = {
        "model": ("LightGBM Regressor (native categorical, gradient boosting)"),
        "preprocessing": (
            "Row-wise FeatureBuilder; categorical features "
            "represented using pandas category with "
            "training-fold vocabularies; unseen categories "
            "mapped to missing values; numeric NaNs retained "
            "for native missing-value handling. "
            "No imputation, no one-hot encoding, no scaling. "
            "Fitted independently within each CV fold."
        ),
        "feature_counts": {
            "raw": Xd.shape[1],
            "before_encoding": (n_features_before_encoding),
            "after_encoding": (n_features_after_encoding),
            "numeric": n_numeric_features,
            "categorical": n_categorical_features,
        },
        "selection_policy": (
            "Select the combination of LightGBM hyperparameters, "
            "feature mode and target transformation with the "
            "lowest mean development CV MAE in USD. "
            "Identical randomly sampled hyperparameter "
            "configurations are evaluated for every target "
            "and feature-mode combination."
        ),
        "search_space": {
            **SPACE,
            "feature_mode": list(common.FEATURE_MODES),
            "target_transform": [
                "log",
                "identity",
            ],
            "objective": "regression",
            "boosting_type": "gbdt",
            "max_depth": -1,
            "subsample_freq": 1,
            "scoring": common.USD_SCORERS["mae"],
        },
        "n_iter": N_ITER,
        "tuning": {
            "method": "RandomizedSearchCV",
            "cv": common.CV_DESC,
            "seed_cv": CV_SEED,
            "seed_search": common.SEED_SEARCH,
            "seed_estimator": (common.SEED_ESTIMATOR),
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
            "target_transform": (target_transform),
            "results": ablation,
        },
        "target_transform_ablation": (target_ablation),
        "train_vs_cv_gap": {
            "dev_train_mae_after_refit": (train_mae),
            "cv_mae_mean": (cv["mae"]["mean"]),
        },
        "feature_importance_type": (
            "Total split gain normalized by total "
            "model gain, on the selected target scale."
        ),
        "importance_top20_gain": importance,
        "boosting_structure": boosting_structure,
        "holdout_mae_by_neighborhood": (by_neighborhood),
        "holdout_mae_by_year": by_year,
        "n_dev": len(yd),
        "n_test": len(yt),
        **test,
        "runtime_seconds": {
            "search_by_combination": (search_times),
            "randomized_search": float(sum(search_times.values())),
            "feature_ablation": (feature_ablation_seconds),
            "target_ablation": (target_ablation_seconds),
            "final_fit": fit_seconds,
            "total": time.perf_counter() - start,
        },
        "library_versions": (common.library_versions(include_lightgbm=True)),
        "limitations": [
            "Randomized search evaluates only a subset of "
            "the full hyperparameter space.",
            "The number of boosting iterations is tuned by "
            "development CV rather than early stopping.",
            "Leaf-wise growth can overfit small datasets, "
            "especially with large leaf counts and small "
            "minimum leaf sizes.",
            "Categorical vocabularies are learned from "
            "training data; unseen categories are treated "
            "as missing values.",
            "Logarithmic target transformation changes "
            "gradients, split gains and leaf predictions.",
            "Gain importance is descriptive and does not establish causal influence.",
            "Correlated predictors may compete for splits, "
            "making individual importance values unstable.",
            "Selected CV performance can be optimistic due to model selection.",
            "Controlled ablations are conditional on the selected configuration.",
            "Holdout subgroup results are descriptive and "
            "may be noisy, particularly for small groups.",
            "Sale-time attributes are included, so this "
            "is a historical transaction valuation task "
            "rather than a strictly pre-sale forecast.",
            "Historical Ames transactions do not establish "
            "current Vietnamese property values.",
        ],
    }

    common.save_json(
        "lightgbm_metrics.json",
        payload,
    )

    model_dir = ROOT / "models"

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        model_dir / "lightgbm_model.joblib",
        compress=3,
    )

    print(
        json.dumps(
            {
                key: payload[key]
                for key in [
                    "best_params",
                    "feature_counts",
                    "cv_mae",
                    "test_mae",
                    "test_rmse",
                    "test_r2",
                    "test_mape_pct",
                    "test_rmsle",
                    "boosting_structure",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
