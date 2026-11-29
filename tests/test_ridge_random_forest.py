"""Ridge and Random Forest result schema and leakage-safe model construction checks."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "research"
FILES = ["ridge_metrics.json", "random_forest_metrics.json"]


@pytest.mark.parametrize("name", FILES)
def test_metrics_schema_when_generated(name):
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{name} not generated; run the corresponding training script")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in [
        "model",
        "preprocessing",
        "best_params",
        "cv_mae",
        "cv_table",
        "n_dev",
        "n_test",
        "test_mae",
        "test_rmse",
        "test_r2",
        "test_mape_pct",
        "runtime_seconds",
        "library_versions",
        "limitations",
    ]:
        assert key in data
    for key in ["selection_policy", "search_space", "tuning"]:
        assert key in data
    assert data["best_params"]["feature_mode"] in ("none", "nonlinear", "all")
    assert data["best_params"]["target_transform"] in ("log", "identity")
    assert data["n_dev"] == 2344 and data["n_test"] == 586
    assert data["cv_mae"]["mean"] > 0
    assert data["test_mae"] > 0 and data["test_rmse"] >= data["test_mae"]
    assert np.isfinite(data["test_r2"]) and data["test_r2"] <= 1
    assert np.isfinite(data["test_mape_pct"]) and data["test_mape_pct"] >= 0
    assert isinstance(data["limitations"], list) and len(data["limitations"]) >= 3


def test_ridge_random_forest_models_build_and_predict():
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline

    from src.preprocessing import make_linear_preprocessor, make_tree_preprocessor
    from src.training import common

    X, y, _, _ = common.load_dev_test()
    Xs, ys = X.iloc[:100], y.iloc[:100]
    models = [
        common.wrap_target(
            Pipeline(
                [
                    ("preprocess", make_linear_preprocessor()),
                    ("estimator", Ridge(alpha=10)),
                ]
            )
        ),
        common.wrap_target(
            Pipeline(
                [
                    ("preprocess", make_tree_preprocessor()),
                    (
                        "estimator",
                        RandomForestRegressor(
                            n_estimators=10, random_state=42, n_jobs=1
                        ),
                    ),
                ]
            )
        ),
    ]
    for model in models:
        model.fit(Xs, ys)
        pred = model.predict(Xs.iloc[:5])
        assert np.isfinite(pred).all() and (pred > 0).all()
