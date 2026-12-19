"""The size of a difference and its interval, on invented counts only."""

import pandas as pd
import pytest
from scipy.stats import binomtest

from analysis.effects import difference, spread, wilson


@pytest.mark.parametrize("k, n", [(0, 10), (10, 10), (3, 17), (1436, 3082)])
def test_wilson_matches_scipy(k, n):
    expected = binomtest(k, n).proportion_ci(method="wilson")

    assert wilson(k, n) == pytest.approx((expected.low, expected.high))


def test_newcombe_interval_matches_the_published_example():
    # Newcombe (1998), method 10: 56 of 70 against 48 of 80.
    found = difference(56, 70, 48, 80)

    assert found.diff_pp == pytest.approx(20.0)
    assert found.low_pp == pytest.approx(5.24, abs=0.01)
    assert found.high_pp == pytest.approx(33.39, abs=0.01)
    assert found.excludes_zero
    assert 0 < found.p_value < 0.05


def test_swapping_the_groups_mirrors_the_interval():
    one, other = difference(3, 20, 9, 30), difference(9, 30, 3, 20)

    assert one.diff_pp == pytest.approx(-other.diff_pp)
    assert one.low_pp == pytest.approx(-other.high_pp)
    assert not one.excludes_zero


@pytest.mark.parametrize("k1, k2", [(0, 0), (10, 20)])
def test_no_p_value_when_nothing_differs(k1, k2):
    assert difference(k1, 10, k2, 20).p_value == 1.0


def test_spread():
    assert spread(pd.Series([0.0, 0.1, 0.2, 0.3, 0.4])) == pytest.approx(
        (5, 0.0, 0.1, 0.2, 0.3, 0.4)
    )
