"""Frozen replay of the published modal allocation signal."""

import pandas as pd

from agents.q_learning import QLearningAgent
from env.action_space import generate_action_space
from features.state_builder import PortfolioContext, StateBuilder
from features.transforms import COMPACT_REGIME_FEATURE_MODE, FeatureMode
from prediction.next_allocation import resolve_q_values, select_modal_model_b_action
from simulation.market_simulator import ASSET_KEYS


class ModalFrozenPolicy:
    """Replay the published target, including its nearest-learned-state fallback."""

    def __init__(self, agent: QLearningAgent, action_space: list[list[float]]) -> None:
        self.agent = agent
        self.action_space = action_space
        self.cache: dict[str, tuple[int, str]] = {}
        self.fallback_months = 0

    def select_action(self, state: list[float]) -> int:
        """Use the product's modal rule without changing the Q-table."""
        key = self.agent.state_key(state)
        if key not in self.cache:
            values, source, _ = resolve_q_values(self.agent, state)
            action, _ = select_modal_model_b_action(values, self.action_space)
            self.cache[key] = action, source
        action, source = self.cache[key]
        self.fallback_months += source != "exact"
        return action


def modal_targets(
    agent: QLearningAgent,
    history: pd.DataFrame,
    evaluation: pd.DataFrame,
    feature_mode: FeatureMode = COMPACT_REGIME_FEATURE_MODE,
) -> pd.DataFrame:
    """Use the causal market state before each evaluation month's return."""
    months = pd.concat([history.iloc[-1:], evaluation])
    builder = StateBuilder(
        months, history_dataset=history.iloc[:-1], feature_mode=feature_mode
    )
    action_space = generate_action_space()
    policy = ModalFrozenPolicy(agent, action_space)
    context = PortfolioContext(weights=[0.25] * len(ASSET_KEYS))
    return pd.DataFrame(
        [
            action_space[policy.select_action(builder.build_state(index, context))]
            for index in range(len(evaluation))
        ],
        columns=list(ASSET_KEYS),
        index=evaluation.index,
    )
