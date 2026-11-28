"""Rebuild CV-selected pipelines and validate full-schema inference inputs."""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from src.data import canonical

def make_frozen_model(name: str, payload: dict):
    """Rebuild the selected pipeline with the hyperparameters already chosen by CV."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Ridge

    from src.preprocessing import (
        make_lightgbm_preprocessor,
        make_linear_preprocessor,
        make_tree_preprocessor,
    )

    params = payload["best_params"].copy()
    target_transform = params.pop("target_transform", "identity")
    if name == "Ridge":
        estimator = Ridge(alpha=float(params["alpha"]))
        preprocessor = make_linear_preprocessor()
    elif name == "Random Forest":
        estimator = RandomForestRegressor(**params, random_state=42, n_jobs=1)
        preprocessor = make_tree_preprocessor()
    elif name == "ElasticNet":
        estimator = ElasticNet(**params, random_state=42)
        preprocessor = make_linear_preprocessor()
    elif name == "LightGBM":
        from lightgbm import LGBMRegressor

        estimator = LGBMRegressor(**params, random_state=42, verbosity=-1, n_jobs=-1)
        preprocessor = make_lightgbm_preprocessor()
    else:
        raise ValueError(f"Unknown model: {name}")

    pipeline = Pipeline([("preprocess", preprocessor), ("estimator", estimator)])
    if target_transform == "log1p":
        return TransformedTargetRegressor(
            regressor=pipeline, func=np.log1p, inverse_func=np.expm1, check_inverse=False
        )
    return TransformedTargetRegressor(regressor=pipeline, check_inverse=False)


def prepare_input(frame, reference):
    """Require every raw predictor; ignore identifiers, never accept target as input."""
    frame = frame.copy()
    frame.columns = [canonical(c) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("Tên cột bị trùng sau khi chuẩn hóa.")
    missing = [c for c in reference.columns if c not in frame]
    if missing:
        raise ValueError("Thiếu cột: " + ", ".join(missing))
    if frame.empty:
        raise ValueError("CSV không có dòng dữ liệu.")
    frame = frame.loc[:, reference.columns].copy()
    for c in reference:
        if pd.api.types.is_numeric_dtype(reference[c]):
            parsed = pd.to_numeric(frame[c], errors="coerce")
            if (frame[c].notna() & parsed.isna()).any() or np.isinf(parsed).any():
                raise ValueError(f"Cột {c} chứa giá trị số không hợp lệ.")
            frame[c] = parsed.astype(float)
        else:
            frame[c] = frame[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return frame
