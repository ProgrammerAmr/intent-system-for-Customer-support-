"""Say how big the difference between two shares is, and how sure we can be.

The size comes first, as 02 asks: with about 10,000 messages a tiny difference
can have a tiny p-value. The interval and the p-value both treat messages as
independent. Messages of one intent are alike, so the true uncertainty is
larger; ``spread`` shows how much the intents differ among themselves.
"""

import math
from typing import NamedTuple

import pandas as pd
from scipy.stats import chi2_contingency, norm

Z_95 = float(norm.ppf(0.975))


class Difference(NamedTuple):
    """Share 1 minus share 2, with its 95% interval, in percentage points."""

    share_1: float
    share_2: float
    diff_pp: float
    low_pp: float
    high_pp: float
    p_value: float

    @property
    def excludes_zero(self) -> bool:
        return self.low_pp > 0 or self.high_pp < 0


class Spread(NamedTuple):
    """How the shares of the intents in one group are spread."""

    intents: int
    lowest: float
    quarter: float
    median: float
    three_quarters: float
    highest: float


def wilson(successes: int, total: int) -> tuple[float, float]:
    """Return the 95% Wilson interval of one share.

    Unlike "share plus or minus two errors", it stays between 0 and 1 and still
    has a width when the share is 0 or 1.
    """
    share = successes / total
    z2 = Z_95**2
    centre = (share + z2 / (2 * total)) / (1 + z2 / total)
    half = (
        Z_95
        * math.sqrt(share * (1 - share) / total + z2 / (4 * total**2))
        / (1 + z2 / total)
    )
    return centre - half, centre + half


def difference(k1: int, n1: int, k2: int, n2: int) -> Difference:
    """Compare k1 of n1 with k2 of n2 (Newcombe's interval for a difference).

    The p-value is support only. It comes from the chi-square test without
    continuity correction, which equals the pooled two-proportion z-test.
    """
    share_1, share_2 = k1 / n1, k2 / n2
    low_1, high_1 = wilson(k1, n1)
    low_2, high_2 = wilson(k2, n2)
    gap = share_1 - share_2
    low = gap - math.hypot(share_1 - low_1, high_2 - share_2)
    high = gap + math.hypot(high_1 - share_1, share_2 - low_2)
    # The test is undefined when every message, or none, has the feature.
    if k1 + k2 in (0, n1 + n2):
        p_value = 1.0
    else:
        table = [[k1, n1 - k1], [k2, n2 - k2]]
        p_value = float(chi2_contingency(table, correction=False).pvalue)
    return Difference(share_1, share_2, 100 * gap, 100 * low, 100 * high, p_value)


def spread(shares: pd.Series) -> Spread:
    """Summarise one share per intent."""
    quarter, median, three_quarters = shares.quantile([0.25, 0.5, 0.75])
    return Spread(
        len(shares),
        float(shares.min()),
        float(quarter),
        float(median),
        float(three_quarters),
        float(shares.max()),
    )
