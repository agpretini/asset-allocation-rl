"""Tabular Double Q-learning with a shared, read-only inference snapshot."""

import random
from collections.abc import Sequence

from agents.q_learning import QLearningAgent


class DoubleQLearningAgent(QLearningAgent):
    """Train two estimators and expose their average to the existing policies."""

    def __init__(self, *, seed: int | None = None, **kwargs) -> None:
        super().__init__(seed=seed, **kwargs)
        self.estimators: tuple[dict[str, list[float]], dict[str, list[float]]] = (
            {},
            {},
        )
        self._update_rng = random.Random(seed)

    def update(
        self,
        state: Sequence[float],
        action_id: int,
        reward: float,
        next_state: Sequence[float],
        done: bool,
    ) -> None:
        """Choose the next action with the updated table and value it with the other."""
        if not 0 <= action_id < self.n_actions:
            raise ValueError("action_id is outside the action space")
        table_id = self._update_rng.randrange(2)
        choosing, evaluating = self.estimators[table_id], self.estimators[1 - table_id]
        state_key = self.state_key(state)
        current = self._estimates(choosing, state_key)
        other_current = self._estimates(evaluating, state_key)
        target = reward
        if not done:
            next_key = self.state_key(next_state)
            next_q = self._estimates(choosing, next_key)
            best_action = max(range(self.n_actions), key=next_q.__getitem__)
            target += (
                self.discount_factor
                * self._estimates(evaluating, next_key)[best_action]
            )
        learning_rate = self._learning_rate_for(state_key, action_id)
        current[action_id] += learning_rate * (target - current[action_id])
        self._get_q_values(state_key)[action_id] = (
            current[action_id] + other_current[action_id]
        ) / 2
        visit_key = (state_key, action_id)
        self.visit_counts[visit_key] = self.visit_counts.get(visit_key, 0) + 1

    def _estimates(self, table: dict[str, list[float]], state_key: str) -> list[float]:
        if state_key not in table:
            table[state_key] = [0.0] * self.n_actions
        return table[state_key]
