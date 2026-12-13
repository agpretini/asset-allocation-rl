"""Shared deterministic market history for holdout and publication tests."""

import json
from dataclasses import asdict
from math import sin
from pathlib import Path

import pandas as pd
import pytest

from agents.training import QLearningTrainingConfig
from prediction.next_allocation import train_allocation_model
from simulation.market_simulator import SimulationConfig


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


@pytest.fixture
def saved_snapshot(tmp_path: Path, market_history: pd.DataFrame) -> Path:
    """Save a tiny existing model independently of operational YAML files."""
    root = tmp_path / "artifacts"
    snapshot = root / "model/run_test"
    snapshot.mkdir(parents=True)
    config = QLearningTrainingConfig(episodes=1, seed=7)
    train_allocation_model(market_history, config).agent.save(
        snapshot / "trained_model.json"
    )
    market_history.to_parquet(snapshot / "monthly_dataset.parquet")
    metadata = {
        "config": "saved_config_only",
        "trained_at": "2026-01-01T10:00:00+00:00",
        "dataset_start": "2018-01-31",
        "dataset_end": "2025-12-31",
        "feature_mode": "compact_regime",
        "training_config": asdict(config),
        "simulation_config": asdict(
            SimulationConfig(episode_count=1, episode_length=18)
        ),
    }
    (snapshot / "metadata.json").write_text(json.dumps(metadata))
    (root / "model/current.json").write_text(json.dumps(snapshot.name))
    return root
