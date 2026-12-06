"""Grid-world environment for tabular reinforcement learning."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["GridWorld", "StepResult"]


@dataclass(frozen=True, slots=True)
class StepResult:
    next_state: tuple[int, int]
    reward: float
    done: bool


class GridWorld:
    """Deterministic finite grid world.

    Moving into a wall or obstacle leaves the agent in place.  Every non-goal
    transition yields ``step_reward``; entering the goal yields ``goal_reward``
    and terminates the episode.
    """

    actions: tuple[str, ...] = ("up", "down", "left", "right")
    _deltas = {
        "up": (-1, 0),
        "down": (1, 0),
        "left": (0, -1),
        "right": (0, 1),
    }

    def __init__(
        self,
        rows: int,
        cols: int,
        start: tuple[int, int] | None = None,
        goal: tuple[int, int] | None = None,
        obstacles: tuple[tuple[int, int], ...] = (),
        step_reward: float = -1.0,
        goal_reward: float = 0.0,
    ) -> None:
        if rows < 2 or cols < 2:
            raise ValueError("rows and cols must be >= 2")
        self.rows = int(rows)
        self.cols = int(cols)
        self.start = start or (0, 0)
        self.goal = goal or (rows - 1, cols - 1)
        self.obstacles = set(obstacles)
        if self.goal in self.obstacles or self.start in self.obstacles:
            raise ValueError("start and goal cannot be obstacles")
        self.step_reward = float(step_reward)
        self.goal_reward = float(goal_reward)
        self.states = tuple(
            (row, col)
            for row in range(rows)
            for col in range(cols)
            if (row, col) not in self.obstacles
        )

    def is_terminal(self, state: tuple[int, int]) -> bool:
        return state == self.goal

    def reset(self) -> tuple[int, int]:
        return self.start

    def step(self, state: tuple[int, int], action: str) -> StepResult:
        if action not in self._deltas:
            raise ValueError(f"unknown action {action!r}")
        if self.is_terminal(state):
            return StepResult(state, 0.0, True)
        delta = self._deltas[action]
        candidate = (state[0] + delta[0], state[1] + delta[1])
        if not (0 <= candidate[0] < self.rows and 0 <= candidate[1] < self.cols):
            candidate = state
        if candidate in self.obstacles:
            candidate = state
        if candidate == self.goal:
            return StepResult(candidate, self.goal_reward, True)
        return StepResult(candidate, self.step_reward, False)
