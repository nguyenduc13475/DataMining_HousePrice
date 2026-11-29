"""Row-wise feature engineering for Ames Housing."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, mode="none"):
        self.mode = mode

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if self.mode == "none":
            return X

        if self.mode not in ("nonlinear", "all"):
            raise ValueError(f"Invalid feature mode: {self.mode}")

        # Nonlinear features

        X["quality_x_living_area"] = X["overall_qual"] * X["gr_liv_area"]

        X["log_lot_area"] = np.log1p(X["lot_area"])

        X["log_living_area"] = np.log1p(X["gr_liv_area"])

        age = (X["yr_sold"] - X["year_built"]).clip(lower=0)
        X["house_age_squared"] = age**2

        X["quality_squared"] = X["overall_qual"] ** 2

        finished = X["bsmtfin_sf_1"] + X["bsmtfin_sf_2"]
        total = X["total_bsmt_sf"]

        X["basement_finished_ratio"] = (finished / total.where(total > 0)).where(
            total != 0, 0.0
        )

        if self.mode == "nonlinear":
            return X

        # Linear and approximately linear derived features

        X["age_at_sale"] = (X["yr_sold"] - X["year_built"]).clip(lower=0)

        X["years_since_remodel"] = (X["yr_sold"] - X["year_remod_add"]).clip(lower=0)

        X["garage_age_at_sale"] = (X["yr_sold"] - X["garage_yr_blt"]).clip(lower=0)

        X["total_bathrooms"] = (
            X["full_bath"]
            + 0.5 * X["half_bath"]
            + X["bsmt_full_bath"]
            + 0.5 * X["bsmt_half_bath"]
        )

        X["deck_and_porch_total_sf"] = (
            X["wood_deck_sf"]
            + X["open_porch_sf"]
            + X["enclosed_porch"]
            + X["screen_porch"]
            + X["3ssn_porch"]
        )

        X["total_finished_sf"] = (
            X["gr_liv_area"] + X["bsmtfin_sf_1"] + X["bsmtfin_sf_2"]
        )

        return X
