"""Holdout comparisons must exclude test data from training and align returns."""

from copy import deepcopy
from math import sqrt

import pandas as pd
import pytest

from agents.training import QLearningTrainingConfig
from backtesting import holdout
from simulation.market_simulator import SimulationConfig


@pytest.mark.parametrize("mode", ["historical", "synthetic"])
def test_holdout_training_is_isolated_and_comparison_is_aligned(
    market_history: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    train = holdout.train_allocation_model
    trained = []

    def record_training(dataset, *args):
        assert dataset.index.min() == market_history.index[12]
        assert dataset.index.max() == market_history.index[71]
        result = train(dataset, *args)
        trained.append((result.agent, deepcopy(result.agent.q_table)))
        return result

    monkeypatch.setattr(holdout, "train_allocation_model", record_training)
    result = holdout.run_holdout_comparison(
        market_history,
        QLearningTrainingConfig(episodes=1, training_mode=mode),
        simulation_config=SimulationConfig(episode_length=18),
    )
    assert len(trained) == 1
    assert trained[0][0].q_table == trained[0][1]
    assert result["split_id"] == 1
    assert result["holdout_months"] == 24
    assert result["holdout_start"] == "2024-01-31"
    assert result["holdout_end"] == "2025-12-31"
    rows = {row["strategy"]: row for row in result["results"]}
    assert set(rows) == {
        "model_b",
        "sp500",
        "sp500_gold_50_50",
        "equal_weight",
        "momentum",
        "inverse_volatility",
    }
    returns = market_history.iloc[72:]["r_sp500"]
    assert rows["sp500"]["total_return"] == pytest.approx((1 + returns).prod() - 1)
    assert rows["sp500"]["sharpe"] == pytest.approx(
        returns.mean() * 12 / (returns.std(ddof=0) * sqrt(12)),
    )
    deltas = {row["baseline"]: row for row in result["model_minus_baselines"]}
    assert deltas["sp500"]["model_minus_sharpe"] == pytest.approx(
        rows["model_b"]["sharpe"] - rows["sp500"]["sharpe"],
    )
    assert deltas["sp500"]["model_minus_total_return"] == pytest.approx(
        rows["model_b"]["total_return"] - rows["sp500"]["total_return"],
    )


def test_holdout_requires_a_complete_split(market_history: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="not enough dates"):
        holdout.run_holdout_comparison(
            market_history.iloc[:83],
            QLearningTrainingConfig(episodes=1),
        )


def test_changing_holdout_returns_cannot_change_training(
    market_history: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = holdout.train_allocation_model
    inputs = []

    def record_training(dataset, *args):
        inputs.append(dataset.copy())
        return train(dataset, *args)

    monkeypatch.setattr(holdout, "train_allocation_model", record_training)
    config = QLearningTrainingConfig(episodes=1)
    holdout.run_holdout_comparison(market_history, config)
    changed = market_history.copy()
    changed.loc[changed.index[72] :, "r_sp500"] += 0.1
    holdout.run_holdout_comparison(changed, config)
    pd.testing.assert_frame_equal(inputs[0], inputs[1])


def test_double_q_holdout_replays_half_step_with_drift_and_fees(
    market_history: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from agents.q_learning import QLearningAgent
    from env.action_space import generate_action_space

    action_space = generate_action_space()
    agent = QLearningAgent(len(action_space))
    agent.q_table["0.0|0.0|0.0|0.0"] = [1.0] + [0.0] * (len(action_space) - 1)
    monkeypatch.setattr(
        holdout, "train_allocation_model", lambda *args: SimpleNamespace(agent=agent)
    )
    result = holdout.run_holdout_comparison(
        market_history,
        QLearningTrainingConfig(episodes=1, algorithm="double_q_learning"),
        include_curves=True,
    )
    assert result["execution"] == "modal_half_step_with_drift"
    first = market_history.iloc[72]
    # Moving halfway from 25% each to 100% Argentina trades 37.5% of capital.
    gross = (
        1 + 0.625 * first.r_arg + 0.125 * (first.r_ced + first.r_sp500 + first.r_gold)
    )
    series = result["equity_curves"]["series"]
    assert series["model_b"][1] == pytest.approx((1 - 0.014 * 0.375) * gross)
    assert series["sp500"][1] == pytest.approx((1 - 0.014 * 0.75) * (1 + first.r_sp500))
