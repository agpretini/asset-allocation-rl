"""Test fixed execution rules and audit simulated next-month market signals."""

from dataclasses import replace

import numpy as np
import pandas as pd

from agents.q_learning import QLearningAgent
from backtesting.engine import run_weight_strategy_backtest
from backtesting.holdout import run_baselines
from backtesting.modal import modal_targets
from experiments.model_b import diagnostic_metrics
from features.state_builder import StateBuilder
from simulation.market_simulator import ASSET_KEYS, RETURN_COLUMNS, MarketSimulator

RULES = ("monthly", "half_step", "quarterly_target")


def execution_targets(proposals: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Transform each modal recommendation using only current and past targets."""
    if rule == "monthly":
        return proposals
    if rule == "quarterly_target":
        return proposals.iloc[::3].reindex(proposals.index, method="ffill")
    if rule != "half_step":
        raise ValueError(f"unknown execution rule: {rule}")
    previous = np.full(len(ASSET_KEYS), 1 / len(ASSET_KEYS))
    targets = []
    for proposal in proposals.to_numpy():
        previous = (previous + proposal) / 2
        targets.append(previous)
    return pd.DataFrame(targets, index=proposals.index, columns=proposals.columns)


def evaluate_turnover(
    agent: QLearningAgent, train: pd.DataFrame, evaluation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay the original target and two fixed variants on the same months."""
    months = pd.concat([train.iloc[-1:], evaluation])
    proposals = modal_targets(agent, train, evaluation).set_axis(months.index[:-1])
    paths = {}
    for rule in RULES:
        targets = execution_targets(proposals, rule)
        paths[rule] = run_weight_strategy_backtest(
            months,
            lambda history: targets.loc[history.index[-1]].tolist(),
            start_index=0,
        )
    paths.update(run_baselines(pd.concat([train, evaluation]), evaluation.index))
    metrics = pd.DataFrame.from_dict(
        {name: diagnostic_metrics(path) for name, path in paths.items()}, orient="index"
    ).rename_axis("strategy")
    # Ex-post attribution: remove timing while preserving average asset exposure.
    returns = evaluation.loc[:, list(RETURN_COLUMNS)].to_numpy()
    for rule in RULES:
        weights = np.asarray(paths[rule]["weights"].tolist())
        metrics.loc[rule, "gross_timing_bps_per_month"] = (
            10_000 * np.mean((weights - weights.mean(axis=0)) * returns, axis=0).sum()
        )
    return metrics.reset_index(), pd.concat(paths, names=["strategy", "date"])


def next_month_signal(history: pd.DataFrame, months: pd.DataFrame) -> pd.DataFrame:
    """Align causal features at t with next-month excess returns at t+1."""
    features = StateBuilder(months, history_dataset=history).market_features.iloc[:-1]
    returns = months.loc[:, list(RETURN_COLUMNS)].iloc[1:].set_axis(features.index)
    excess = returns.sub(returns.mean(axis=1), axis=0)
    return features.join(excess).dropna()


def audit_simulator(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    simulator: MarketSimulator,
    episodes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit each synthetic feature signal against an unconditional synthetic rule."""
    sample = replace(
        simulator, config=replace(simulator.config, episode_count=episodes)
    )
    synthetic = pd.concat(
        [next_month_signal(train, episode) for episode in sample.stream_episodes()],
        ignore_index=True,
    )
    historical = next_month_signal(
        train.iloc[:-1], pd.concat([train.iloc[-1:], validation])
    )
    columns = list(RETURN_COLUMNS)
    default = str(synthetic[columns].mean().idxmax())
    features = historical.columns.difference(columns, sort=False)
    details, summary = [], []
    for feature in features:
        grouped = synthetic.groupby(feature)[columns]
        means = grouped.mean()
        leaders = means.idxmax(axis=1).to_dict()
        for level, row in means.iterrows():
            actual = historical.loc[historical[feature] == level, columns]
            details.append(
                {
                    "feature": feature,
                    "level": level,
                    "synthetic_count": grouped.size()[level],
                    "historical_count": len(actual),
                    "synthetic_preferred_asset": leaders[level],
                    **{f"synthetic_{key}": value for key, value in row.items()},
                    **{
                        f"historical_{key}": value
                        for key, value in actual.mean().items()
                    },
                }
            )
        recommended = historical[feature].map(leaders).fillna(default)
        relative = np.array(
            [
                historical.at[date, asset] - historical.at[date, default]
                for date, asset in recommended.items()
            ]
        )
        synthetic_increment = means.max(axis=1) - means[default]
        summary.append(
            {
                "feature": feature,
                "default_asset": default,
                "historical_months": len(relative),
                "different_choices": int((recommended != default).sum()),
                "historical_wins": int((relative > 0).sum()),
                "historical_increment_bps": 10_000 * relative.mean(),
                "synthetic_increment_bps": 10_000
                * np.average(synthetic_increment, weights=grouped.size()),
            }
        )
    return pd.DataFrame(summary), pd.DataFrame(details)
