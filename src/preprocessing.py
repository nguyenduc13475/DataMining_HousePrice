"""Algorithm-specific preprocessing fitted inside training folds."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import FeatureBuilder


class LightGBMFrame(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.cols_ = X.columns.tolist()

        self.cats_ = {
            c: list(X[c].dropna().astype(str).unique())
            for c in X
            if not pd.api.types.is_numeric_dtype(X[c])
        }

        return self

    def transform(self, X):
        Z = X[self.cols_].copy()

        for c, categories in self.cats_.items():
            Z[c] = pd.Categorical(
                Z[c].astype("string"),
                categories=categories,
            )

        for c in Z.columns:
            if c not in self.cats_:
                Z[c] = Z[c].astype("float32")

        return Z


def make_numeric_categorical_preprocessor(mode, scale_numeric):
    numeric = make_column_selector(dtype_include=np.number)
    categorical = make_column_selector(dtype_exclude=np.number)

    num_steps = [
        (
            "impute",
            SimpleImputer(
                strategy="median",
                add_indicator=True,
                keep_empty_features=True,
            ),
        )
    ]

    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))

    num = Pipeline(num_steps)

    cat = Pipeline(
        [
            (
                "fill",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                    keep_empty_features=True,
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    pre = ColumnTransformer(
        [
            ("num", num, numeric),
            ("cat", cat, categorical),
        ]
    )

    return Pipeline(
        [
            ("feature_builder", FeatureBuilder(mode=mode)),
            ("pre", pre),
        ]
    )


def make_linear_preprocessor(mode="none"):
    return make_numeric_categorical_preprocessor(
        mode=mode,
        scale_numeric=True,
    )


def make_tree_preprocessor(mode="none"):
    return make_numeric_categorical_preprocessor(
        mode=mode,
        scale_numeric=False,
    )


def make_lightgbm_preprocessor(mode="none"):
    return Pipeline(
        [
            ("feature_builder", FeatureBuilder(mode=mode)),
            ("frame", LightGBMFrame()),
        ]
    )


def make_preprocessor(algorithm, mode="none"):
    name = algorithm.lower().replace("_", "").replace("-", "").replace(" ", "")

    if name in ("ridge", "elasticnet"):
        return make_linear_preprocessor(mode)

    if name in ("rf", "randomforest"):
        return make_tree_preprocessor(mode)

    if name in ("lightgbm", "lgbm"):
        return make_lightgbm_preprocessor(mode)

    raise ValueError(f"Unknown algorithm: {algorithm}")
