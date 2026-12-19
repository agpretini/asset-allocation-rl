"""Chronology, selection isolation and product-policy diagnostic regression tests."""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest
import yaml

from agents.training import QLearningTrainingConfig
from backtesting.modal import ModalFrozenPolicy
from config.paths import PROJECT_ROOT
from experiments import model_b_search
from experiments.model_b import (
    diagnostic_metrics,
    evaluate_agent,
    rank_candidates,
    train_and_diagnose,
    validation_windows,
)
from prediction.next_allocation import predict_allocations, train_allocation_model
from simulation.market_simulator import SimulationConfig


def test_windows_reserve_test_and_never_overlap(market_history: pd.DataFrame) -> None:
    windows, development, test = validation_windows(market_history, 48, 12, 24)
    assert len(windows) == 2
    assert test.index.equals(market_history.index[-24:])
    assert development.index[-1] < test.index[0]
    for train, validation in windows:
        assert len(train) == 48 and len(validation) == 12
        assert (
            train.index[-1]
            < validation.index[0]
            <= validation.index[-1]
            < test.index[0]
        )
    assert not windows[0][1].index.intersection(windows[1][1].index).size


def test_modal_matches_product_and_evaluation_does_not_mutate(
    market_history: pd.DataFrame,
) -> None:
    train, test = market_history.iloc[:60], market_history.iloc[60:72]
    agent = train_allocation_model(
        train, QLearningTrainingConfig(episodes=1, seed=7)
    ).agent
    before = deepcopy(agent.__dict__)
    prediction = predict_allocations(train, agent)[1]
    from env.action_space import generate_action_space
    from features.state_builder import PortfolioContext, StateBuilder

    builder = StateBuilder(train)
    state = builder.build_state(len(train) - 1, PortfolioContext([0.25] * 4))
    assert len(state) == 4
    policy = ModalFrozenPolicy(agent, generate_action_space())
    assert policy.select_action(state) == prediction.action_id
    report, paths = evaluate_agent(agent, train, test)
    assert len(report) == 7
    assert all(path.index.equals(test.index) for path in paths.values())
    assert agent.q_table == before["q_table"]
    assert agent.visit_counts == before["visit_counts"]
    assert agent.epsilon == before["epsilon"]
    assert report["summed_cost_fraction"].ge(0).all()
    assert report["cost_drag"].ge(-1e-12).all()


def test_cost_diagnostic_keeps_the_same_gross_actions() -> None:
    path = pd.DataFrame(
        {
            "portfolio_return": [0.1, -0.05],
            "net_portfolio_return": [0.09, -0.06],
            "turnover": [0.5, 0.5],
            "rebalance_cost": [0.01, 0.01],
        }
    )
    row = diagnostic_metrics(path)
    assert row["gross_total_return"] == pytest.approx(1.1 * 0.95 - 1)
    assert row["total_return"] == pytest.approx(1.09 * 0.94 - 1)
    assert row["cost_drag"] == pytest.approx(1.1 * 0.95 - 1.09 * 0.94)
    assert row["summed_cost_fraction"] == pytest.approx(0.02)
    loss = diagnostic_metrics(
        pd.DataFrame({"portfolio_return": [-0.1], "turnover": [0.0]})
    )
    assert loss["maximum_drawdown"] == pytest.approx(-0.1)


def ranking_data() -> pd.DataFrame:
    rows = []
    for candidate, sharpes in enumerate(([4.0, -2.0], [0.8, 0.8])):
        for seed, sharpe in enumerate(sharpes):
            for strategy, value in [("modal", sharpe), ("inverse_volatility", 0.5)]:
                rows.append(
                    dict(
                        candidate=candidate,
                        window=0,
                        seed=seed,
                        strategy=strategy,
                        sharpe=value,
                        average_turnover=0.1,
                        phase="validation",
                    )
                )
    return pd.DataFrame(rows)


def test_ranking_penalizes_instability_and_refuses_test() -> None:
    rows = ranking_data()
    assert (
        rank_candidates(rows, "inverse_volatility", "modal").iloc[0]["candidate"] == 1
    )
    with pytest.raises(ValueError, match="validation"):
        rank_candidates(rows.assign(phase="test"), "inverse_volatility", "modal")
    rows.loc[(rows.candidate == 1) & (rows.seed == 1), "seed"] = 2
    with pytest.raises(ValueError, match="windows and seeds"):
        rank_candidates(rows, "inverse_volatility", "modal")


def test_simulator_seed_changes_with_agent_seed(
    monkeypatch: pytest.MonkeyPatch, market_history: pd.DataFrame
) -> None:
    original = model_b_search.train_and_diagnose
    assert original is train_and_diagnose
    import experiments.model_b as module

    real_train = module.train_allocation_model
    seen = []

    def record(data, config, **kwargs):
        seen.append(kwargs["simulation_config"].seed)
        return real_train(data, config, **kwargs)

    monkeypatch.setattr(module, "train_allocation_model", record)
    config = QLearningTrainingConfig(episodes=1, training_mode="synthetic", seed=7)
    simulation = SimulationConfig(episode_length=18)
    train_and_diagnose(
        market_history.iloc[:60], market_history.iloc[60:62], config, simulation
    )
    train_and_diagnose(
        market_history.iloc[:60],
        market_history.iloc[60:62],
        replace(config, seed=99),
        simulation,
    )
    assert seen == [7, 99]


def test_search_never_observes_test_and_resume_is_safe(
    tmp_path: Path, market_history: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "dataset.parquet"
    market_history.to_parquet(dataset)
    config = yaml.safe_load(
        (PROJECT_ROOT / "src/config/model_b_search.yaml").read_text()
    )
    config_path = tmp_path / "search.yaml"
    config_path.write_text(yaml.safe_dump(config))
    calls = []

    def fake_train(train, evaluation, training_config, simulation):
        assert train.index[-1] < evaluation.index[0]
        assert evaluation.index[-1] < market_history.index[-24]
        calls.append((train.index[-1], evaluation.index[-1], training_config.seed))
        return (
            pd.DataFrame(
                [
                    dict(
                        strategy=s,
                        sharpe=training_config.episodes / 100,
                        average_turnover=0.1,
                    )
                    for s in ["modal", "execution", "inverse_volatility"]
                ]
            ),
            {},
            None,
        )

    monkeypatch.setattr(model_b_search, "train_and_diagnose", fake_train)
    args = argparse.Namespace(
        config=config_path,
        dataset=dataset,
        pilot=True,
        dry_run=False,
        output_dir=tmp_path / "output",
    )
    model_b_search.search(args)
    assert len(calls) == 8
    assert not (args.output_dir / "test.csv").exists()
    selection = (args.output_dir / "selection.json").read_bytes()
    model_b_search.search(args)
    assert len(calls) == 8
    assert (args.output_dir / "selection.json").read_bytes() == selection
    # Older completed or interrupted runs omitted the default algorithm.
    protocol_path = args.output_dir / "protocol.json"
    legacy = json.loads(protocol_path.read_text())
    del legacy["base_config"]["algorithm"]
    protocol_path.write_text(json.dumps(legacy))
    legacy_bytes = protocol_path.read_bytes()
    model_b_search.search(args)
    assert len(calls) == 8
    assert protocol_path.read_bytes() == legacy_bytes
    assert (
        json.loads((args.output_dir / "selection.json").read_text())["protocol_sha256"]
        == sha256(legacy_bytes).hexdigest()
    )
    # Changing only reserved-test returns cannot change a fresh search's ranking.
    market_history.loc[market_history.index[-24:], "r_arg"] = 0.9
    market_history.to_parquet(dataset)
    with pytest.raises(ValueError, match="resume protocol differs"):
        model_b_search.search(args)
    args.output_dir = tmp_path / "other"
    model_b_search.search(args)
    assert (
        json.loads((args.output_dir / "selection.json").read_text())["training_config"]
        == json.loads(selection)["training_config"]
    )
    # Evaluation rejects changed data before it can train any final agent.
    market_history.loc[market_history.index[-1], "r_arg"] = 0.8
    market_history.to_parquet(dataset)
    with pytest.raises(ValueError, match="dataset changed"):
        model_b_search.evaluate(args.output_dir)


def test_final_evaluation_uses_frozen_config_without_ranking(
    tmp_path: Path, market_history: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    from dataclasses import asdict

    from agents.q_learning import QLearningAgent

    dataset = tmp_path / "dataset.parquet"
    market_history.to_parquet(dataset)
    protocol = {
        "dataset": str(dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "settings": {
            "train_months": 48,
            "validation_months": 12,
            "test_months": 24,
            "seeds": [7, 42],
        },
        "simulation": asdict(SimulationConfig(episode_length=18)),
        "base_config": asdict(QLearningTrainingConfig(episodes=4)),
        "pilot": True,
        "warning": "Previously inspected historical period.",
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol))
    selection = {
        "training_config": asdict(QLearningTrainingConfig(episodes=2)),
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection))
    before = selection_path.read_bytes()
    calls = []

    def fake_train(train, evaluation, config, simulation):
        assert train.index[-1] < evaluation.index[0]
        assert evaluation.index.equals(market_history.index[-24:])
        assert len(train) == 60
        calls.append((config.episodes, config.seed))
        path = pd.DataFrame(
            {"portfolio_return": [0.01] * 24, "turnover": [0.0] * 24},
            index=evaluation.index,
        )
        report = pd.DataFrame([{"strategy": "modal", **diagnostic_metrics(path)}])
        return report, {"modal": path}, QLearningAgent(286)

    def reject_ranking(*args, **kwargs):
        raise AssertionError("test must not rank candidates")

    monkeypatch.setattr(model_b_search, "train_and_diagnose", fake_train)
    monkeypatch.setattr(model_b_search, "rank_candidates", reject_ranking)
    model_b_search.evaluate(tmp_path)
    assert calls == [(2, 7), (2, 42), (4, 7), (4, 42)]
    assert selection_path.read_bytes() == before
    assert set(pd.read_csv(tmp_path / "test.csv").phase) == {"test"}
    assert (tmp_path / "summary.md").exists()
    with pytest.raises(ValueError, match="already evaluated"):
        model_b_search.evaluate(tmp_path)
