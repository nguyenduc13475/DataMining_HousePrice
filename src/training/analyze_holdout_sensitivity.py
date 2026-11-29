"""Post-selection holdout sensitivity analysis."""

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyRegressor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation import metrics
from src.research_demo import make_frozen_model
from src.training import common

MODELS = {
    "ridge": "Ridge",
    "elasticnet": "ElasticNet",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
}

AREA_RULE = 4000

N_BOOT = 5000
BOOT_SEED = 0

CONFIDENCE_LEVEL = 0.95


def paired_bootstrap(
    truth,
    reference_pred,
    candidate_pred,
):
    reference_error = np.abs(truth - reference_pred)

    candidate_error = np.abs(truth - candidate_pred)

    differences = candidate_error - reference_error

    rng = np.random.default_rng(BOOT_SEED)

    n = len(truth)

    indices = rng.integers(
        0,
        n,
        size=(N_BOOT, n),
    )

    mae_differences = differences[indices].mean(axis=1)

    tail = (1.0 - CONFIDENCE_LEVEL) / 2.0

    lower, upper = np.quantile(
        mae_differences,
        [tail, 1.0 - tail],
    )

    return {
        "mae_difference_candidate_minus_reference": (float(differences.mean())),
        "bootstrap_ci": [
            float(lower),
            float(upper),
        ],
        "confidence_level": (CONFIDENCE_LEVEL),
        "share_rows_candidate_better": float(
            np.mean(candidate_error < reference_error)
        ),
        "share_rows_reference_better": float(
            np.mean(reference_error < candidate_error)
        ),
    }


def main():
    Xd, yd, Xt, yt = common.load_dev_test()

    truth = yt.to_numpy(
        dtype=float,
    )

    predictions = {}
    payloads = {}

    # Refit the previously selected configurations.

    for slug, name in MODELS.items():
        path = common.RESULTS_DIR / f"{slug}_metrics.json"

        payload = json.loads(
            path.read_text(
                encoding="utf-8",
            )
        )

        payloads[slug] = payload

        model = make_frozen_model(
            name,
            payload,
        )

        model.fit(
            Xd,
            yd,
        )

        predictions[slug] = np.asarray(
            model.predict(Xt),
            dtype=float,
        )

    # Reference model chosen using development CV only.

    reference = min(
        MODELS,
        key=lambda slug: payloads[slug]["cv_mae"]["mean"],
    )

    # Constant median baseline fitted on development data.

    baseline = DummyRegressor(
        strategy="median",
    )

    baseline.fit(
        Xd,
        yd,
    )

    predictions["median_baseline"] = np.asarray(
        baseline.predict(Xt),
        dtype=float,
    )

    # Feature-based atypical observations.

    area = Xt["gr_liv_area"].to_numpy(
        dtype=float,
    )

    atypical = area > AREA_RULE
    keep = ~atypical

    output = {
        "note": (
            "Post-selection descriptive analysis only. "
            "No holdout-based hyperparameter or model selection."
        ),
        "reference_model": reference,
        "reference_selection": ("Minimum mean development CV MAE."),
        "n_holdout": len(truth),
        "area_rule_sqft": AREA_RULE,
        "n_excluded": int(atypical.sum()),
        "n_retained": int(keep.sum()),
        "full_holdout": {},
        "holdout_without_atypical": {},
        "paired_bootstrap": {
            "n_boot": N_BOOT,
            "seed": BOOT_SEED,
            "comparisons": {},
        },
        "atypical_rows": [],
    }

    for slug, prediction in predictions.items():
        output["full_holdout"][slug] = metrics(
            truth,
            prediction,
        )

        output["holdout_without_atypical"][slug] = metrics(
            truth[keep],
            prediction[keep],
        )

        if slug != reference:
            output["paired_bootstrap"]["comparisons"][slug] = paired_bootstrap(
                truth,
                predictions[reference],
                prediction,
            )

    for i in np.flatnonzero(atypical):
        row = {
            "raw_row_id": int(Xt.index[i]),
            "gr_liv_area": float(area[i]),
            "sale_price": float(truth[i]),
            "sale_condition": str(Xt["sale_condition"].iloc[i]),
            "predictions": {slug: float(pred[i]) for slug, pred in predictions.items()},
        }

        output["atypical_rows"].append(row)

    common.save_json(
        "holdout_sensitivity.json",
        output,
    )

    print(
        json.dumps(
            {
                "reference_model": reference,
                "n_excluded": (output["n_excluded"]),
                "full_holdout": (output["full_holdout"]),
                "holdout_without_atypical": (output["holdout_without_atypical"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
