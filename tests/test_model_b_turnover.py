"""Guard the timing of experimental target changes and signal measurement."""

import numpy as np
import pandas as pd

from experiments.model_b_turnover import execution_targets, next_month_signal
from simulation.market_simulator import ASSET_KEYS, RETURN_COLUMNS


def test_execution_rules_only_use_targets_available_at_the_decision() -> None:
    proposals = pd.DataFrame(
        np.eye(4),
        index=pd.date_range("2025-01-31", periods=4, freq="ME"),
        columns=list(ASSET_KEYS),
    )
    half = execution_targets(proposals, "half_step")
    np.testing.assert_allclose(half.iloc[0], [0.625, 0.125, 0.125, 0.125])
    np.testing.assert_allclose(half.iloc[1], [0.3125, 0.5625, 0.0625, 0.0625])
    quarter = execution_targets(proposals, "quarterly_target")
    np.testing.assert_allclose(quarter, proposals.iloc[[0, 0, 0, 3]])
    altered = proposals.copy()
    altered.iloc[-1] = proposals.iloc[0]
    for rule in ("half_step", "quarterly_target"):
        pd.testing.assert_frame_equal(
            execution_targets(proposals, rule).iloc[:-1],
            execution_targets(altered, rule).iloc[:-1],
        )


def test_signal_uses_next_month_returns(market_history: pd.DataFrame) -> None:
    history = market_history.iloc[:48]
    months = market_history.iloc[48:53]
    signal = next_month_signal(history, months)
    assert signal.index.equals(months.index[:-1])
    future_returns = months.loc[:, list(RETURN_COLUMNS)].iloc[1:]
    expected = future_returns.sub(future_returns.mean(axis=1), axis=0)
    np.testing.assert_allclose(signal.loc[:, list(RETURN_COLUMNS)], expected)

    altered = months.copy()
    altered.loc[months.index[-1], "vix"] *= 10
    pd.testing.assert_frame_equal(signal, next_month_signal(history, altered))
