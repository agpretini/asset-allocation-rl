"""Validation-only Model B selection and diagnostics on historical monthly data."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from agents.q_learning import QLearningAgent
from agents.training import QLearningTrainingConfig
from backtesting.agents import CostAwareFrozenPolicy, run_agent_backtest
from backtesting.holdout import run_baselines
from backtesting.modal import ModalFrozenPolicy
from data.preprocessing import (
    validate_complete_monthly_index,
    validate_no_missing_values,
)
from env.portfolio_env import PortfolioEnv
from evaluation.metrics import calculate_performance_metrics
from features.state_builder import StateBuilder
from prediction.next_allocation import train_allocation_model
from simulation.market_simulator import ASSET_KEYS, SimulationConfig


class DiagnosticExecutionPolicy(CostAwareFrozenPolicy):
    """Count the execution policy's unseen-state/action-zero fallback."""

    fallback_months = 0

    def select_action(self, state: list[float]) -> int:
        """Record missing states while preserving the existing execution rule."""
        self.fallback_months += self.agent.state_key(state) not in self.agent.q_table
        return super().select_action(state)


def diagnostic_metrics(path: pd.DataFrame) -> dict[str, float]:
    """Compare gross and net performance for the same actions, not a new policy."""
    gross = path["portfolio_return"]
    net = path.get("net_portfolio_return", gross)
    values = (1 + net).cumprod()
    metrics = calculate_performance_metrics(net, values, path["turnover"])
    gross_values = (1 + gross).cumprod()
    metrics.update(
        total_return=float(values.iloc[-1] - 1),
        gross_total_return=float(gross_values.iloc[-1] - 1),
        gross_sharpe=calculate_performance_metrics(gross, gross_values)["sharpe"],
        cost_drag=float(gross_values.iloc[-1] - values.iloc[-1]),
        summed_cost_fraction=float(path.get("rebalance_cost", pd.Series([0.0])).sum()),
        rebalance_months=int((path["turnover"] > 1e-12).sum()),
    )
    # Include the initial capital so a loss in the first month is not hidden.
    anchored = pd.Series([1.0, *values])
    metrics["maximum_drawdown"] = float((anchored / anchored.cummax() - 1).min())
    if "weights" in path:
        for index, asset in enumerate(ASSET_KEYS):
            metrics[f"mean_weight_{asset}"] = float(
                path["weights"].map(lambda weights: weights[index]).mean()
            )
    return metrics


def evaluate_agent(
    agent: QLearningAgent, train: pd.DataFrame, evaluation: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Evaluate both frozen policies and all five references on identical dates."""
    if train.index[-1] >= evaluation.index[0]:
        raise ValueError("training must end before evaluation")
    data = pd.concat([train.iloc[-1:], evaluation])
    paths = {}
    for name in ("execution", "modal"):
        env = PortfolioEnv(data, StateBuilder(data, history_dataset=train.iloc[:-1]))
        policy = (
            DiagnosticExecutionPolicy(agent, env.action_space)
            if name == "execution"
            else ModalFrozenPolicy(agent, env.action_space)
        )
        paths[name] = run_agent_backtest(env, policy)
        assert paths[name].index.equals(evaluation.index)
        paths[name].attrs["fallback_months"] = getattr(policy, "fallback_months", 0)
    paths.update(run_baselines(pd.concat([train, evaluation]), evaluation.index))
    rows = []
    for strategy, path in paths.items():
        rows.append(
            {
                "strategy": strategy,
                **diagnostic_metrics(path),
                "fallback_months": path.attrs.get("fallback_months", 0),
            }
        )
    return pd.DataFrame(rows), paths


def validation_windows(
    dataset: pd.DataFrame, train_months: int, validation_months: int, test_months: int
) -> tuple[list[tuple[pd.DataFrame, pd.DataFrame]], pd.DataFrame, pd.DataFrame]:
    """Reserve the tail before constructing nonoverlapping validation windows."""
    validate_complete_monthly_index(dataset)
    validate_no_missing_values(dataset)
    if min(train_months, validation_months, test_months) < 1:
        raise ValueError("window lengths must be positive")
    development = dataset.iloc[:-test_months]
    test = dataset.iloc[-test_months:]
    windows = [
        (
            development.iloc[end - train_months : end],
            development.iloc[end : end + validation_months],
        )
        for end in range(
            train_months, len(development) - validation_months + 1, validation_months
        )
    ]
    if len(windows) < 2:
        raise ValueError(
            "need at least two validation windows before the reserved test"
        )
    return windows, development, test


def build_candidates(
    base: QLearningTrainingConfig, search_space: dict
) -> list[QLearningTrainingConfig]:
    """Expand named training settings without maintaining a second config schema."""
    names = list(search_space)
    if not names or any(not search_space[name] for name in names):
        raise ValueError("search_space must contain nonempty lists")
    if "seed" in names or "training_mode" in names:
        raise ValueError(
            "seeds are separate and training_mode is fixed by the base model"
        )
    candidates = [
        replace(base, **dict(zip(names, values, strict=True)))
        for values in product(*(search_space[name] for name in names))
    ]
    for candidate in candidates:
        if candidate.episodes < 1:
            raise ValueError("episodes must be positive")
    return candidates


def rank_candidates(
    diagnostics: pd.DataFrame, benchmark: str, policy: str
) -> pd.DataFrame:
    """Rank validation excess Sharpe by mean minus dispersion; test is forbidden."""
    if set(diagnostics["phase"]) != {"validation"}:
        raise ValueError("ranking accepts validation results only")
    keys = ["candidate", "window", "seed"]
    model = diagnostics.loc[diagnostics["strategy"] == policy]
    reference = diagnostics.loc[diagnostics["strategy"] == benchmark, [*keys, "sharpe"]]
    paired = model.merge(
        reference, on=keys, suffixes=("", "_benchmark"), validate="one_to_one"
    )
    if len(paired) != len(model) or paired.empty:
        raise ValueError("missing benchmark rows")
    paired["excess_sharpe"] = paired["sharpe"] - paired["sharpe_benchmark"]
    coordinates = [
        set(zip(group["window"], group["seed"], strict=True))
        for _, group in paired.groupby("candidate")
    ]
    if any(grid != coordinates[0] for grid in coordinates):
        raise ValueError("candidates must share validation windows and seeds")
    if (
        not np.isfinite(paired[["sharpe", "excess_sharpe", "average_turnover"]])
        .all()
        .all()
    ):
        raise ValueError("non-finite selection metrics")
    ranked = (
        paired.groupby("candidate")
        .agg(
            mean_excess_sharpe=("excess_sharpe", "mean"),
            dispersion=("excess_sharpe", lambda values: values.std(ddof=0)),
            mean_sharpe=("sharpe", "mean"),
            mean_turnover=("average_turnover", "mean"),
            observations=("excess_sharpe", "count"),
        )
        .reset_index()
    )
    if ranked["observations"].nunique() != 1:
        raise ValueError("candidates must have the same validation observations")
    ranked["score"] = ranked["mean_excess_sharpe"] - ranked["dispersion"]
    return ranked.sort_values(
        ["score", "mean_turnover", "candidate"], ascending=[False, True, True]
    )


def train_and_diagnose(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    config: QLearningTrainingConfig,
    simulation: SimulationConfig,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], QLearningAgent]:
    """Reuse training with independent agent/simulator seeds and frozen evaluation."""
    trained = train_allocation_model(
        train, config, simulation_config=replace(simulation, seed=config.seed)
    )
    report, paths = evaluate_agent(trained.agent, train, evaluation)
    models = report["strategy"].isin(["execution", "modal"])
    visited = {state for state, _ in trained.agent.visit_counts}
    report["visited_states"] = models.map({True: len(visited)})
    coverage = len(trained.agent.visit_counts) / (108 * trained.agent.n_actions)
    report["state_action_coverage"] = models.map({True: coverage})
    return report, paths, trained.agent
