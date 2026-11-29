"""Export shared row-wise features and frozen experiment splits."""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import DATA, read_dataset
from src.features import FeatureBuilder
from src.protocol import (
    CV_FOLDS,
    CV_SEED,
    SEED,
    TEST_SIZE,
    holdout_indices,
    make_cv,
)
from src.training.common import FEATURE_MODES

OUT = ROOT / "data" / "processed"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    X, y = read_dataset()

    dev_idx, test_idx = holdout_indices(len(y))

    X_dev = X.iloc[dev_idx]
    X_test = X.iloc[test_idx]

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_counts = {}
    feature_files = {}

    # Export all three feature-engineering configurations.

    for mode in FEATURE_MODES:
        builder = FeatureBuilder(mode=mode)

        train = builder.fit_transform(X_dev)
        test = builder.transform(X_test)

        train_filename = f"train_features_{mode}.csv"
        test_filename = f"test_features_{mode}.csv"

        train.to_csv(
            OUT / train_filename,
            index=False,
        )

        test.to_csv(
            OUT / test_filename,
            index=False,
        )

        feature_counts[mode] = train.shape[1]

        feature_files[mode] = {
            "train": train_filename,
            "test": test_filename,
        }

        # Preserve the existing Streamlit preview filenames.

        if mode == "all":
            train.to_csv(
                OUT / "train_features.csv",
                index=False,
            )

            test.to_csv(
                OUT / "test_features.csv",
                index=False,
            )

        print(
            f"{mode}: train={train.shape}, test={test.shape}",
            flush=True,
        )

    # Targets are shared across all feature modes.

    pd.DataFrame(
        {
            "sale_price": y.iloc[dev_idx].to_numpy(),
        }
    ).to_csv(
        OUT / "train_targets.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "sale_price": y.iloc[test_idx].to_numpy(),
        }
    ).to_csv(
        OUT / "test_targets.csv",
        index=False,
    )

    # Row positions in the original Ames dataset.
    # These are not PID or Order values.

    pd.DataFrame(
        {
            "raw_row_id": dev_idx,
        }
    ).to_csv(
        OUT / "train_row_ids.csv",
        index=False,
    )

    pd.DataFrame(
        {
            "raw_row_id": test_idx,
        }
    ).to_csv(
        OUT / "test_row_ids.csv",
        index=False,
    )

    # Export the common CV protocol.
    # dev_row refers to the zero-based position in the exported
    # development feature and target files.

    folds = []

    for fold, (tr, va) in enumerate(
        make_cv().split(X_dev),
        start=1,
    ):
        folds.extend(
            {
                "fold": fold,
                "dev_row": int(idx),
                "role": "train",
            }
            for idx in tr
        )

        folds.extend(
            {
                "fold": fold,
                "dev_row": int(idx),
                "role": "validation",
            }
            for idx in va
        )

    pd.DataFrame(folds).to_csv(
        OUT / "cv_folds.csv",
        index=False,
    )

    # CSV does not preserve pandas dtypes automatically.

    categorical_columns = X.select_dtypes(exclude="number").columns.tolist()

    numeric_columns = X.select_dtypes(include="number").columns.tolist()

    manifest = {
        "source_data": str(DATA.relative_to(ROOT)),
        "source_data_sha256": file_hash(DATA),
        "source_data_py_sha256": file_hash(ROOT / "src" / "data.py"),
        "source_features_py_sha256": file_hash(ROOT / "src" / "features.py"),
        "source_protocol_py_sha256": file_hash(ROOT / "src" / "protocol.py"),
        "raw_samples": len(X),
        "raw_predictors": X.shape[1],
        "feature_counts": feature_counts,
        "feature_files": feature_files,
        "default_preview_mode": "all",
        "train_rows": len(dev_idx),
        "test_rows": len(test_idx),
        "split": {
            "method": "train_test_split",
            "test_size": TEST_SIZE,
            "random_state": SEED,
            "shuffle": True,
        },
        "cv": {
            "method": "KFold",
            "n_splits": CV_FOLDS,
            "shuffle": True,
            "random_state": CV_SEED,
        },
        "categorical_columns": categorical_columns,
        "numeric_columns": numeric_columns,
        "csv_reading_policy": (
            "Preserve categorical columns as object dtype. "
            "In particular, ms_subclass is nominal, not numeric."
        ),
        "processing_level": (
            "Row-wise feature engineering only. "
            "Imputation, encoding and scaling must be "
            "fitted independently within each CV training fold."
        ),
        "training_input_policy": (
            "The research pipelines consume raw predictors "
            "from src.data.read_dataset and apply FeatureBuilder "
            "internally. Do not apply engineered features twice."
        ),
        "test_target_policy": (
            "Holdout targets are reserved for evaluation after model selection."
        ),
        "row_index_policy": ("raw_row_id and dev_row are zero-based row positions."),
    }

    (OUT / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print(
        "Shared data exported:",
        OUT.relative_to(ROOT),
        flush=True,
    )


if __name__ == "__main__":
    main()
