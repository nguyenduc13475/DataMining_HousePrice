"""Collect and compare frozen model evaluation results."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "research"

MODELS = {
    "ridge": "Ridge",
    "elasticnet": "ElasticNet",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}


def main():
    rows = []
    missing = []

    for slug, name in MODELS.items():
        path = RESULTS_DIR / f"{slug}_metrics.json"

        if not path.exists():
            missing.append(name)
            continue

        data = json.loads(
            path.read_text(
                encoding="utf-8",
            )
        )

        params = data["best_params"]

        rows.append(
            {
                "model": name,
                "feature_mode": (params["feature_mode"]),
                "target_transform": (params["target_transform"]),
                "raw_predictors": (data["feature_counts"]["raw"]),
                "features_before_encoding": (data["feature_counts"]["before_encoding"]),
                "features_after_encoding": (data["feature_counts"]["after_encoding"]),
                "n_dev": data["n_dev"],
                "n_test": data["n_test"],
                "cv_mae_mean": (data["cv_mae"]["mean"]),
                "cv_mae_std": (data["cv_mae"]["std"]),
                "cv_rmse_mean": (data["cv_table"]["rmse"]["mean"]),
                "cv_r2_mean": (data["cv_table"]["r2"]["mean"]),
                "cv_mape_pct_mean": (data["cv_table"]["mape"]["mean"]),
                "test_mae": data["test_mae"],
                "test_rmse": data["test_rmse"],
                "test_r2": data["test_r2"],
                "test_mape_pct": (data["test_mape_pct"]),
                "test_rmsle": (data["test_rmsle"]),
                "runtime_seconds": (data["runtime_seconds"]["total"]),
            }
        )

    if missing:
        print(
            "Missing results:",
            ", ".join(missing),
        )

        print("Complete all four training scripts before comparing models.")

        return

    frame = pd.DataFrame(rows)

    frame = frame.sort_values(
        "cv_mae_mean",
        kind="stable",
    ).reset_index(drop=True)

    frame.insert(
        0,
        "cv_rank",
        frame["cv_mae_mean"].rank(method="min").astype(int),
    )

    frame.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False,
    )

    columns = [
        "cv_rank",
        "model",
        "feature_mode",
        "target_transform",
        "cv_mae_mean",
        "test_mae",
        "test_rmse",
        "test_r2",
        "test_mape_pct",
    ]

    print(frame[columns].round(4).to_string(index=False))

    best = frame.iloc[0]

    print(
        "\nSelected by minimum mean development CV MAE:",
        best["model"],
    )


if __name__ == "__main__":
    main()
