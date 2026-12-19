"""Guard drift, cost timing and continuation across evaluation periods."""

import numpy as np
import pandas as pd
import pytest

from backtesting.drift import replay_with_drift
from simulation.market_simulator import ASSET_KEYS, RETURN_COLUMNS


def test_drift_moves_weights_and_half_step_trades_from_those_weights() -> None:
    dates = pd.date_range("2025-01-31", periods=2, freq="ME")
    targets = pd.DataFrame(0.25, index=dates, columns=list(ASSET_KEYS))
    returns = pd.DataFrame(
        [[1.0, 0, 0, 0], [0, 0.1, 0, 0]], index=dates, columns=list(RETURN_COLUMNS)
    )
    full = replay_with_drift(targets, returns)
    half = replay_with_drift(targets, returns, step=0.5)
    for path in (full, half):
        assert path.iloc[0].turnover == 0
        np.testing.assert_allclose(
            path.iloc[0].post_return_weights, [0.4, 0.2, 0.2, 0.2]
        )
        np.testing.assert_allclose(path.iloc[1].pre_trade_weights, [0.4, 0.2, 0.2, 0.2])
    np.testing.assert_allclose(half.iloc[1].weights, [0.325, 0.225, 0.225, 0.225])
    assert full.iloc[1].turnover == pytest.approx(0.15)
    assert half.iloc[1].turnover == pytest.approx(0.075)
    assert half.iloc[1].portfolio_value == pytest.approx(
        1.25 * (1 - 0.014 * 0.075) * 1.0225
    )
    pd.testing.assert_frame_equal(
        half.iloc[:1], replay_with_drift(targets.iloc[:1], returns.iloc[:1], step=0.5)
    )


def test_passive_single_asset_turnover_only_pays_initial_trade() -> None:
    dates = pd.date_range("2025-01-31", periods=2, freq="ME")
    targets = pd.DataFrame([[0, 0, 1, 0]] * 2, index=dates, columns=list(ASSET_KEYS))
    returns = pd.DataFrame(
        [[0.2, 0.3, 0.1, 0.2], [0.2, 0.1, -0.05, 0.3]],
        index=dates,
        columns=list(RETURN_COLUMNS),
    )
    path = replay_with_drift(targets, returns)
    assert path.turnover.tolist() == pytest.approx([0.75, 0])
    assert path.portfolio_value.iloc[-1] == pytest.approx(
        (1 - 0.014 * 0.75) * 1.1 * 0.95
    )


def test_appending_new_month_preserves_original_data_and_uses_overlap(
    market_history: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    from runpy import run_path

    from config.paths import PROJECT_ROOT
    from data.loaders import get_configured_tickers, load_config

    append_months = run_path(
        str(PROJECT_ROOT / "analysis/diagnostics/model_b_turnover/run_drift.py")
    )["append_months"]
    config = load_config()
    frozen = market_history.iloc[:11].copy()
    closes = (
        pd.DataFrame(
            [100.0, 110.0],
            index=pd.to_datetime(["2018-11-30", "2018-12-31"]),
            columns=get_configured_tickers(config)[:1],
        )
        .reindex(columns=get_configured_tickers(config))
        .ffill(axis=1)
    )

    def download(tickers, start_date, end_date):
        assert tickers == closes.columns.tolist()
        assert start_date == "2018-11-01"
        assert end_date == "2019-01-01"
        return closes

    monkeypatch.setitem(append_months.__globals__, "download_close_prices", download)
    pd.testing.assert_frame_equal(
        append_months(frozen, frozen.index[-1], config), frozen
    )
    extended = append_months(frozen, pd.Timestamp("2018-12-31"), config)
    pd.testing.assert_frame_equal(extended.iloc[:-1], frozen, check_dtype=False)
    assert extended.iloc[-1].r_sp500 == pytest.approx(0.1)
    assert extended.iloc[-1].price_sp500 == pytest.approx(
        frozen.iloc[-1].price_sp500 * 1.1
    )
    closes.loc["2018-12-31", "GLD"] = np.nan
    with pytest.raises(ValueError, match="missing or invalid ticker prices"):
        append_months(frozen, pd.Timestamp("2018-12-31"), config)
