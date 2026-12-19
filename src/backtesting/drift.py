"""Replay with weights marked to market before each rebalance."""

import numpy as np
import pandas as pd

from agents.q_learning import QLearningAgent
from backtesting.benchmarks import load_configured_benchmarks
from backtesting.modal import modal_targets
from backtesting.strategies import (
    equal_weight_strategy,
    momentum_strategy,
    volatility_weighted_strategy,
)
from simulation.market_simulator import ASSET_KEYS, RETURN_COLUMNS

REBALANCE_COST = 0.014


def replay_with_drift(
    targets: pd.DataFrame, returns: pd.DataFrame, *, step: float = 1.0
) -> pd.DataFrame:
    """Apply the step to pre-trade weights and carry market drift into next month."""
    if targets.empty or not targets.index.equals(returns.index):
        raise ValueError("targets and returns must cover the same nonempty dates")
    proposed = targets.loc[:, list(ASSET_KEYS)].to_numpy(dtype=float)
    growth = 1 + returns.loc[:, list(RETURN_COLUMNS)].to_numpy(dtype=float)
    if not (
        0 < step <= 1
        and np.isfinite(proposed).all()
        and np.all(proposed >= 0)
        and np.allclose(proposed.sum(axis=1), 1, rtol=0, atol=1e-12)
        and np.isfinite(growth).all()
        and np.all(growth > 0)
    ):
        raise ValueError("invalid step, target weights or asset returns")

    pre_trade = np.full(len(ASSET_KEYS), 1 / len(ASSET_KEYS))
    portfolio_value = 1.0
    rows = []
    for proposal, asset_growth in zip(proposed, growth, strict=True):
        traded = pre_trade + step * (proposal - pre_trade)
        turnover = 0.5 * np.abs(traded - pre_trade).sum()
        cost = REBALANCE_COST * turnover
        ending_positions = traded * asset_growth
        gross_growth = ending_positions.sum()
        post_return = ending_positions / gross_growth
        net_growth = (1 - cost) * gross_growth
        portfolio_value *= net_growth
        rows.append(
            {
                "target_weights": proposal.tolist(),
                "pre_trade_weights": pre_trade.tolist(),
                "weights": traded.tolist(),
                "post_return_weights": post_return.tolist(),
                "portfolio_return": gross_growth - 1,
                "net_portfolio_return": net_growth - 1,
                "turnover": turnover,
                "rebalance_cost": cost,
                "portfolio_value": portfolio_value,
            }
        )
        pre_trade = post_return
    return pd.DataFrame(rows, index=returns.index)


def drift_baselines(
    history: pd.DataFrame, evaluation: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Generate baseline targets using the same dates and pre-trade accounting."""
    dataset = pd.concat([history, evaluation])
    paths = {}
    for benchmark in load_configured_benchmarks():
        weights = [benchmark.weights[column] for column in RETURN_COLUMNS]
        targets = pd.DataFrame(
            [weights] * len(evaluation),
            index=evaluation.index,
            columns=list(ASSET_KEYS),
        )
        paths[benchmark.key] = replay_with_drift(targets, evaluation)
    for name, strategy in (
        ("equal_weight", equal_weight_strategy),
        ("momentum", momentum_strategy),
        ("inverse_volatility", volatility_weighted_strategy),
    ):
        targets = pd.DataFrame(
            [strategy(dataset.iloc[:n]) for n in range(len(history), len(dataset))],
            index=evaluation.index,
            columns=list(ASSET_KEYS),
        )
        paths[name] = replay_with_drift(targets, evaluation)
    return paths


def drift_model_paths(
    agent: QLearningAgent, history: pd.DataFrame, evaluation: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Compare full and half steps against exactly the same frozen modal signal."""
    targets = modal_targets(agent, history, evaluation)
    return {
        "monthly": replay_with_drift(targets, evaluation),
        "half_step": replay_with_drift(targets, evaluation, step=0.5),
    }
