"""Rebuild CV-selected models and prepare full-schema inference inputs."""

import numpy as np
import pandas as pd

from src.data import canonical
from src.training.common import FEATURE_MODES


def make_frozen_model(name: str, payload: dict):
    """Rebuild an unfitted model using its CV-selected configuration."""

    params = payload["best_params"].copy()

    target_transform = params.pop("target_transform")
    feature_mode = params.pop("feature_mode")

    if target_transform not in ("log", "identity"):
        raise ValueError(f"Unsupported target transformation: {target_transform}")

    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unsupported feature mode: {feature_mode}")

    use_log = target_transform == "log"

    name = name.lower().replace("_", "").replace("-", "").replace(" ", "")

    if name == "ridge":
        from src.training.train_ridge import make_model

    elif name == "elasticnet":
        from src.training.train_elasticnet import make_model

    elif name in ("rf", "randomforest"):
        from src.training.train_random_forest import make_model

    elif name in ("lightgbm", "lgbm"):
        from src.training.train_lightgbm import make_model

    else:
        raise ValueError(f"Unknown model: {name}")

    return make_model(
        log=use_log,
        mode=feature_mode,
        **params,
    )


def prepare_input(frame: pd.DataFrame, reference: pd.DataFrame):
    """Validate and normalize raw predictors before model inference."""

    frame = frame.copy()

    frame.columns = [canonical(c) for c in frame.columns]

    if frame.columns.duplicated().any():
        raise ValueError("Tên cột bị trùng sau khi chuẩn hóa.")

    missing = [c for c in reference.columns if c not in frame.columns]

    if missing:
        raise ValueError("Thiếu cột: " + ", ".join(missing))

    if frame.empty:
        raise ValueError("CSV không có dòng dữ liệu.")

    # Retain only raw predictors in their original order.
    # Identifiers, targets and extra columns are excluded.

    frame = frame.loc[:, reference.columns].copy()

    for c in reference.columns:
        if c == "ms_subclass":
            # CSV readers may infer integer-valued categorical
            # identifiers as either integers or floats.

            parsed = pd.to_numeric(
                frame[c],
                errors="coerce",
            )

            invalid = (
                (frame[c].notna() & parsed.isna())
                | np.isinf(parsed)
                | (parsed.notna() & (parsed % 1 != 0))
            )

            if invalid.any():
                raise ValueError(f"Cột {c} chứa mã phân loại không hợp lệ.")

            frame[c] = parsed.map(
                lambda v: str(int(v)) if pd.notna(v) else np.nan
            ).astype(object)

        elif pd.api.types.is_numeric_dtype(reference[c]):
            parsed = pd.to_numeric(
                frame[c],
                errors="coerce",
            )

            invalid = (frame[c].notna() & parsed.isna()) | np.isinf(parsed)

            if invalid.any():
                raise ValueError(f"Cột {c} chứa giá trị số không hợp lệ.")

            frame[c] = parsed.astype(float)

        else:
            frame[c] = (
                frame[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
            )

    return frame
