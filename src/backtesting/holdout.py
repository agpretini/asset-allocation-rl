"""Compare Model B and existing baselines on the last walk-forward test window."""

import pandas as pd

from agents.training import QLearningTrainingConfig
from backtesting.agents import CostAwareFrozenPolicy, run_agent_backtest
from backtesting.benchmarks import run_benchmarks
from backtesting.drift import drift_baselines, replay_with_drift
from backtesting.engine import run_weight_strategy_backtest
from backtesting.modal import modal_targets
from backtesting.splitter import generate_walk_forward_splits
from backtesting.strategies import (
    equal_weight_strategy,
    momentum_strategy,
    volatility_weighted_strategy,
)
from data.preprocessing import (
    validate_complete_monthly_index,
    validate_no_missing_values,
)
from env.portfolio_env import PortfolioEnv
from evaluation.comparison import build_model_comparison
from evaluation.report import build_performance_report
from features.state_builder import StateBuilder
from features.transforms import COMPACT_REGIME_FEATURE_MODE, FeatureMode
from prediction.next_allocation import train_allocation_model
from simulation.market_simulator import SimulationConfig

DOUBLE_Q_EXECUTION = "modal_half_step_with_drift"


def run_holdout_comparison(
    dataset: pd.DataFrame,
    training_config: QLearningTrainingConfig,
    feature_mode: FeatureMode = COMPACT_REGIME_FEATURE_MODE,
    simulation_config: SimulationConfig | None = None,
    include_curves: bool = False,
) -> dict:
    """Train before the latest test window and compare all its monthly returns."""
    validate_complete_monthly_index(dataset)
    validate_no_missing_values(dataset)
    split = generate_walk_forward_splits(dataset.index)[-1]
    train = dataset.loc[split.train_start : split.validation_end]
    training = train_allocation_model(
        train,
        training_config,
        feature_mode,
        simulation_config,
    )
    # Seed the first holdout decision with the previous month's observed state.
    # The environment applies that decision to the first holdout month's return.
    evaluation = dataset.loc[train.index[-1] : split.test_end]
    use_half_step = training_config.algorithm == "double_q_learning"
    if use_half_step:
        returns = evaluation.iloc[1:]
        targets = modal_targets(training.agent, train, returns, feature_mode)
        model = replay_with_drift(targets, returns, step=0.5)
        baselines = drift_baselines(train, returns)
    else:
        env = PortfolioEnv(
            evaluation,
            StateBuilder(
                evaluation, feature_mode=feature_mode, history_dataset=train.iloc[:-1]
            ),
        )
        model = run_agent_backtest(
            env,
            CostAwareFrozenPolicy(
                training.agent, env.action_space, env.transaction_cost
            ),
        )
        baselines = run_baselines(dataset, model.index)
    results = {"model_b": model, **baselines}
    report = build_performance_report(results)
    if use_half_step:
        for name, result in results.items():
            values = pd.concat(
                [pd.Series([1.0]), result["portfolio_value"]], ignore_index=True
            )
            report.loc[name, "maximum_drawdown"] = (values / values.cummax() - 1).min()
    report["final_value"] = [
        float(result["portfolio_value"].iloc[-1]) for result in results.values()
    ]
    report["total_return"] = report["final_value"] - 1.0
    combined, deltas = build_model_comparison(
        report.loc[["model_b"]],
        report.drop(index="model_b"),
        model_name="model_b",
    )
    deltas["model_minus_total_return"] = (
        report.loc["model_b", "total_return"]
        - report.drop(index="model_b")["total_return"]
    )
    output = {
        "split_id": split.split_id,
        "training_start": train.index[0].date().isoformat(),
        "training_end": train.index[-1].date().isoformat(),
        "holdout_start": model.index[0].date().isoformat(),
        "holdout_end": model.index[-1].date().isoformat(),
        "holdout_months": len(model),
        "risk_free_rate": 0.0,
        "results": combined.rename_axis("strategy").reset_index().to_dict("records"),
        "model_minus_baselines": deltas.reset_index().to_dict("records"),
    }
    if use_half_step:
        output["execution"] = DOUBLE_Q_EXECUTION
    if include_curves:
        values = pd.DataFrame(
            {name: result["portfolio_value"] for name, result in results.items()}
        )
        output["equity_curves"] = {
            "dates": [
                train.index[-1].date().isoformat(),
                *values.index.strftime("%Y-%m-%d"),
            ],
            "series": {name: [1.0, *values[name].tolist()] for name in results},
        }
    return output


def run_baselines(
    dataset: pd.DataFrame, dates: pd.DatetimeIndex
) -> dict[str, pd.DataFrame]:
    """Evaluate the existing five references on exactly the requested months."""
    results = run_benchmarks(dataset.loc[dates])
    for name, strategy in {
        "equal_weight": equal_weight_strategy,
        "momentum": momentum_strategy,
        "inverse_volatility": volatility_weighted_strategy,
    }.items():
        results[name] = run_weight_strategy_backtest(
            dataset.loc[: dates[-1]],
            strategy,
            start_index=dataset.index.get_loc(dates[0]) - 1,
        )
    return results
