import io

import pandas as pd
import pytest

from src.data import read_dataset
from src.research_demo import prepare_input


def test_csv_round_trip():
    X, _ = read_dataset()
    original = X.iloc[:3]
    raw = pd.read_csv(io.StringIO(original.to_csv(index=False)))
    raw["SalePrice"] = 999
    actual = prepare_input(raw, X)
    pd.testing.assert_frame_equal(
        actual, original.reset_index(drop=True), check_dtype=False
    )


def test_missing_column_and_invalid_number():
    X, _ = read_dataset()
    with pytest.raises(ValueError, match="Thiếu cột"):
        prepare_input(X.iloc[:2].drop(columns=["gr_liv_area"]), X)
    bad = X.iloc[:2].copy()
    bad["gr_liv_area"] = "invalid"
    with pytest.raises(ValueError, match="gr_liv_area"):
        prepare_input(bad, X)
