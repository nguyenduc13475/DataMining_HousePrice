import numpy as np
import pytest

from src.demo_interval import bounds, radius


def test_finite_sample_rank():
    assert radius(np.arange(1, 101)) == 96
    with pytest.raises(ValueError):
        radius([1, 2])


def test_bounds():
    lo, hi = bounds([5, 100], 10)
    assert np.array_equal(lo, [0, 90])
    assert np.array_equal(hi, [15, 110])
