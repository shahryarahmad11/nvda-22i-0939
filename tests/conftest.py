from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_bars(n: int = 120, seed: int = 0, start: str = "2020-01-01") -> pd.DataFrame:
    """Synthetic, contract-valid business-day bars (not real NVDA data)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
    volume = rng.integers(1_000_000, 5_000_000, n)
    return pd.DataFrame({"date": dates, "open": open_, "high": high, "low": low,
                         "close": close, "volume": volume})


@pytest.fixture
def bars() -> pd.DataFrame:
    return make_bars()
