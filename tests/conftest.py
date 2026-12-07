"""Shared deterministic market history for holdout and publication tests."""

from math import sin

import pandas as pd
import pytest


@pytest.fixture
def market_history() -> pd.DataFrame:
    """Two standard rolling splits with varying monthly asset returns."""
    dates = pd.date_range("2018-01-31", periods=96, freq="ME")
    dataset = pd.DataFrame(
        {
            "usd_ars": [100 + i for i in range(96)],
            "vix": [20 + 5 * sin(i) for i in range(96)],
        },
        index=dates,
    )
    for number, asset in enumerate(("arg", "ced", "sp500", "gold")):
        returns = pd.Series(
            [0.01 + 0.03 * sin(i + number) for i in range(96)],
            index=dates,
        )
        dataset[f"r_{asset}"] = returns
        dataset[f"price_{asset}"] = 100 * (1 + returns).cumprod()
    return dataset
