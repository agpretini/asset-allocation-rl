"""Verify cross-table updates and the existing inference snapshot contract."""

from pathlib import Path

import pandas as pd
import pytest

from agents.double_q_learning import DoubleQLearningAgent
from agents.q_learning import QLearningAgent
from config.models import load_model_config
from prediction.next_allocation import predict_allocations, train_allocation_model


def test_cross_table_update_and_terminal_target() -> None:
    # Seeds 1 and 0 select opposite estimators on the first update.
    for seed, side in ((1, 0), (0, 1)):
        agent = DoubleQLearningAgent(n_actions=2, seed=seed, learning_rate=1)
        start, end = [0], [1]
        key = agent.state_key(end)
        choosing, evaluating = agent.estimators[side], agent.estimators[1 - side]
        choosing[key] = [4.0, 1.0]
        evaluating[key] = [2.0, 9.0]
        agent.update(start, 1, 1.0, end, False)
        assert choosing[agent.state_key(start)][1] == pytest.approx(1 + 0.95 * 2)
        assert evaluating[agent.state_key(start)][1] == 0
        assert agent.q_values_for_state(start)[1] == pytest.approx((1 + 0.95 * 2) / 2)

    agent = DoubleQLearningAgent(n_actions=2, seed=1, learning_rate=1)
    agent.estimators[0][agent.state_key(end)] = [10.0, 100.0]
    agent.estimators[1][agent.state_key(end)] = [10.0, 100.0]
    agent.update(start, 0, -0.3, end, True)
    assert agent.q_values_for_state(start) == [-0.15, 0.0]


def test_configured_double_agent_saves_a_compatible_inference_snapshot(
    market_history: pd.DataFrame, tmp_path: Path
) -> None:
    from dataclasses import replace

    config, feature_mode = load_model_config("double_q_model_b")
    dataset = market_history.iloc[:36]
    agent = train_allocation_model(
        dataset, replace(config, episodes=2), feature_mode
    ).agent
    assert isinstance(agent, DoubleQLearningAgent)
    loaded = QLearningAgent.load(agent.save(tmp_path / "trained_model.json"))
    assert loaded.q_table == agent.q_table
    assert predict_allocations(dataset, loaded) == predict_allocations(dataset, agent)
    assert load_model_config("selected_synthetic_model")[0].algorithm == "q_learning"
