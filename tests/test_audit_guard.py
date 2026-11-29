import numpy as np
import pandas as pd

from scripts.audit_models import TrainingRangeGuard


def test_range_guard_uses_fit_only_and_preserves_missing():
    train = pd.DataFrame({"x": [1.0, 3.0, np.nan], "cat": ["a", "b", "c"]})
    val = pd.DataFrame({"x": [100.0, -100.0, np.nan], "cat": ["d", "e", "f"]})
    g = TrainingRangeGuard().fit(train)
    z = g.transform(val)
    assert z.x.iloc[:2].tolist() == [3.0, 1.0]
    assert pd.isna(z.x.iloc[2]) and z.cat.equals(val.cat)
    assert val.x.iloc[0] == 100.0
