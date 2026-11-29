"""Export full-development fitted preprocessing previews.

These outputs are for inspection only, not cross-validation.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_dataset
from src.preprocessing import (
    make_lightgbm_preprocessor,
    make_linear_preprocessor,
    make_tree_preprocessor,
)
from src.protocol import holdout_indices
from src.training.common import FEATURE_MODES

OUT = ROOT / "data" / "fitted_previews"


def export_matrix(name, mode, factory, train, test):
    processor = factory(mode=mode)

    train_matrix = np.asarray(
        processor.fit_transform(train),
        dtype=float,
    )

    test_matrix = np.asarray(
        processor.transform(test),
        dtype=float,
    )

    names = processor.named_steps["pre"].get_feature_names_out().tolist()

    column_names = [f"feature_{i:03d}" for i in range(len(names))]

    train_frame = pd.DataFrame(
        train_matrix,
        columns=column_names,
    )

    test_frame = pd.DataFrame(
        test_matrix,
        columns=column_names,
    )

    mapping = pd.DataFrame(
        {
            "column": column_names,
            "transformer_feature": names,
        }
    )

    prefixes = [f"{name}_{mode}"]

    if mode == "all":
        prefixes.append(name)

    for prefix in prefixes:
        train_frame.to_csv(
            OUT / f"{prefix}_train_numeric.csv",
            index=False,
        )

        test_frame.to_csv(
            OUT / f"{prefix}_test_numeric.csv",
            index=False,
        )

        mapping.to_csv(
            OUT / f"{prefix}_columns.csv",
            index=False,
        )

    print(
        f"{name}/{mode}: train={train_matrix.shape}, test={test_matrix.shape}",
        flush=True,
    )

    return {
        "train_rows": train_matrix.shape[0],
        "test_rows": test_matrix.shape[0],
        "output_features": train_matrix.shape[1],
    }


def export_lightgbm(mode, train, test):
    processor = make_lightgbm_preprocessor(
        mode=mode,
    )

    train_frame = processor.fit_transform(train)
    test_frame = processor.transform(test)

    categorical_columns = [
        c
        for c in train_frame.columns
        if isinstance(
            train_frame[c].dtype,
            pd.CategoricalDtype,
        )
    ]

    category_levels = {
        c: train_frame[c].cat.categories.tolist() for c in categorical_columns
    }

    def numeric_view(frame):
        frame = frame.copy()

        for c in categorical_columns:
            frame[c] = frame[c].cat.codes.astype("int32")

        return frame

    train_numeric = numeric_view(train_frame)
    test_numeric = numeric_view(test_frame)

    prefixes = [f"lightgbm_{mode}"]

    if mode == "all":
        prefixes.append("lightgbm")

    for prefix in prefixes:
        train_numeric.to_csv(
            OUT / f"{prefix}_train_numeric_view.csv",
            index=False,
        )

        test_numeric.to_csv(
            OUT / f"{prefix}_test_numeric_view.csv",
            index=False,
        )

        (OUT / f"{prefix}_category_levels.json").write_text(
            json.dumps(
                category_levels,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    print(
        f"lightgbm/{mode}: train={train_frame.shape}, test={test_frame.shape}",
        flush=True,
    )

    return {
        "train_rows": train_frame.shape[0],
        "test_rows": test_frame.shape[0],
        "output_features": train_frame.shape[1],
        "categorical_features": len(categorical_columns),
    }


def main():
    X, y = read_dataset()

    dev_idx, test_idx = holdout_indices(len(y))

    train = X.iloc[dev_idx]
    test = X.iloc[test_idx]

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = {
        "linear": {},
        "tree": {},
        "lightgbm": {},
    }

    for mode in FEATURE_MODES:
        manifest["linear"][mode] = export_matrix(
            "linear",
            mode,
            make_linear_preprocessor,
            train,
            test,
        )

        manifest["tree"][mode] = export_matrix(
            "tree",
            mode,
            make_tree_preprocessor,
            train,
            test,
        )

        manifest["lightgbm"][mode] = export_lightgbm(
            mode,
            train,
            test,
        )

    manifest["default_preview_mode"] = "all"

    manifest["usage_policy"] = (
        "Diagnostic previews fitted on the complete development set. "
        "Do not use these matrices as inputs to cross-validation. "
        "Each CV training fold must fit its own preprocessing."
    )

    manifest["lightgbm_numeric_view"] = (
        "Category codes are diagnostic only. "
        "Code -1 represents missing or unseen categories. "
        "Use the original pandas categorical representation "
        "for native LightGBM training."
    )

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
        "Fitted preprocessing previews exported.",
        flush=True,
    )


if __name__ == "__main__":
    main()
