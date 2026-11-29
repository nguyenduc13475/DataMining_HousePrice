"""Post-hoc model reproduction and extrapolation sensitivity audit."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_dataset
from src.demo_interval import fit_demo
from src.evaluation import metrics
from src.protocol import holdout_indices, make_cv
from src.research_demo import make_frozen_model

RESULTS_DIR = ROOT / "results" / "research"
OUT = ROOT / "results" / "audit"

MODELS = {
    "ridge": "Ridge",
    "elasticnet": "ElasticNet",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}


class TrainingRangeGuard(
    BaseEstimator,
    TransformerMixin,
):
    """Clip numerical features to their training-fold ranges."""

    def fit(self, X, y=None):
        numeric = X.select_dtypes(include=np.number)

        self.lower_ = numeric.min()
        self.upper_ = numeric.max()

        return self

    def transform(self, X):
        Z = X.copy()

        columns = self.lower_.index

        Z[columns] = Z[columns].clip(
            lower=self.lower_,
            upper=self.upper_,
            axis=1,
        )

        return Z


def evaluate(model, X, y, dev_idx, test_idx):
    X_dev = X.iloc[dev_idx]
    y_dev = y.iloc[dev_idx]

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    folds = []

    for tr, va in make_cv().split(X_dev):
        candidate = clone(model)

        candidate.fit(
            X_dev.iloc[tr],
            y_dev.iloc[tr],
        )

        prediction = candidate.predict(X_dev.iloc[va])

        folds.append(
            metrics(
                y_dev.iloc[va],
                prediction,
            )
        )

    cv_mean = {}

    for key in folds[0]:
        values = [fold[key] for fold in folds]

        cv_mean[key] = (
            float(np.mean(values)) if all(v is not None for v in values) else None
        )

    candidate = clone(model)

    candidate.fit(
        X_dev,
        y_dev,
    )

    prediction = candidate.predict(X_test)

    return {
        "cv": folds,
        "cv_mean": cv_mean,
        "test": metrics(
            y_test,
            prediction,
        ),
    }


def main():
    X, y = read_dataset()

    dev_idx, test_idx = holdout_indices(len(y))

    output = {
        "note": (
            "Post-hoc reproduction of frozen configurations. "
            "TrainingRangeGuard is an exploratory sensitivity "
            "analysis, not a newly selected model or independent test."
        ),
        "models": {},
    }

    for slug, name in MODELS.items():
        path = RESULTS_DIR / f"{slug}_metrics.json"

        payload = json.loads(
            path.read_text(
                encoding="utf-8",
            )
        )

        model = make_frozen_model(
            name,
            payload,
        )

        result = evaluate(
            model,
            X,
            y,
            dev_idx,
            test_idx,
        )

        stored_test = {
            key: payload[f"test_{key}"]
            for key in (
                "mae",
                "rmse",
                "r2",
                "mape_pct",
                "rmsle",
            )
        }

        result["stored_test"] = stored_test

        result["reproduction_difference"] = {
            key: (
                result["test"][key] - value
                if value is not None and result["test"][key] is not None
                else None
            )
            for key, value in stored_test.items()
        }

        # Exploratory extrapolation sensitivity.
        # Apply the range guard after FeatureBuilder and before
        # imputation, encoding and scaling.

        if slug in ("ridge", "elasticnet"):
            guarded_model = clone(model)

            preprocessor = guarded_model.regressor.named_steps["preprocess"]

            preprocessor.steps.insert(
                1,
                (
                    "training_range_guard",
                    TrainingRangeGuard(),
                ),
            )

            result["range_guard"] = evaluate(
                guarded_model,
                X,
                y,
                dev_idx,
                test_idx,
            )

        output["models"][slug] = result

        print(
            name,
            result["test"],
            flush=True,
        )

    _, demo_info, _ = fit_demo(X, y)

    output["demo"] = demo_info

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = OUT / "model_audit.json"

    path.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(
        "Audit saved:",
        path.relative_to(ROOT),
    )


if __name__ == "__main__":
    main()
