"""Tabular value iteration, policy iteration, Q-learning and SARSA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gridworld import GridWorld

__all__ = [
    "ValueIterationResult",
    "QResult",
    "value_iteration",
    "policy_iteration",
    "q_learning",
    "sarsa",
    "run_policy",
]


@dataclass(slots=True)
class ValueIterationResult:
    values: dict[tuple[int, int], float]
    policy: dict[tuple[int, int], str]
    iterations: int
    converged: bool


@dataclass(slots=True)
class QResult:
    q_table: dict[tuple[tuple[int, int], str], float]
    policy: dict[tuple[int, int], str]
    episode_returns: list[float]

    def greedy_action(self, state: tuple[int, int]) -> str:
        return self.policy[state]


def _validate_mdp(env: GridWorld, gamma: float) -> None:
    if not 0.0 <= gamma < 1.0:
        raise ValueError("gamma must be in [0, 1)")
    if not env.states:
        raise ValueError("environment has no states")


def _best_action(env: GridWorld, state, values, gamma: float) -> tuple[str, float]:
    best_action = env.actions[0]
    best_value = float("-inf")
    for action in env.actions:
        transition = env.step(state, action)
        candidate = transition.reward + gamma * values[transition.next_state]
        if candidate > best_value:
            best_value = candidate
            best_action = action
    return best_action, best_value


def value_iteration(
    env: GridWorld,
    gamma: float = 0.9,
    theta: float = 1e-6,
    max_iterations: int = 1000,
) -> ValueIterationResult:
    _validate_mdp(env, gamma)
    if theta <= 0:
        raise ValueError("theta must be positive")
    values = {state: 0.0 for state in env.states}
    policy = {state: env.actions[0] for state in env.states}
    converged = False
    iterations = max_iterations
    for step in range(1, max_iterations + 1):
        iterations = step
        delta = 0.0
        for state in env.states:
            if env.is_terminal(state):
                continue
            action, candidate = _best_action(env, state, values, gamma)
            delta = max(delta, abs(candidate - values[state]))
            values[state] = candidate
            policy[state] = action
        if delta < theta:
            converged = True
            break
    return ValueIterationResult(values, policy, iterations, converged)


def policy_iteration(
    env: GridWorld,
    gamma: float = 0.9,
    theta: float = 1e-6,
    max_iterations: int = 1000,
) -> ValueIterationResult:
    _validate_mdp(env, gamma)
    policy = {state: env.actions[0] for state in env.states}
    values = {state: 0.0 for state in env.states}
    iterations = max_iterations
    for step in range(1, max_iterations + 1):
        iterations = step
        # Policy evaluation.
        for _ in range(10_000):
            delta = 0.0
            for state in env.states:
                if env.is_terminal(state):
                    continue
                transition = env.step(state, policy[state])
                candidate = transition.reward + gamma * values[transition.next_state]
                delta = max(delta, abs(candidate - values[state]))
                values[state] = candidate
            if delta < theta:
                break
        # Policy improvement.
        stable = True
        for state in env.states:
            if env.is_terminal(state):
                continue
            action, _ = _best_action(env, state, values, gamma)
            if action != policy[state]:
                policy[state] = action
                stable = False
        if stable:
            return ValueIterationResult(values, policy, iterations, True)
    return ValueIterationResult(values, policy, iterations, False)


def _epsilon_greedy(
    env: GridWorld,
    state,
    q_table,
    epsilon: float,
    rng: np.random.Generator,
) -> str:
    if rng.random() < epsilon:
        return env.actions[int(rng.integers(0, len(env.actions)))]
    return max(env.actions, key=lambda action: q_table[(state, action)])


def _policy_from_q(env: GridWorld, q_table) -> dict[tuple[int, int], str]:
    return {
        state: max(env.actions, key=lambda action: q_table[(state, action)]) for state in env.states
    }


def q_learning(
    env: GridWorld,
    episodes: int = 500,
    alpha: float = 0.1,
    gamma: float = 0.9,
    epsilon: float = 0.1,
    seed: int | None = 0,
    max_steps: int = 100,
) -> QResult:
    _validate_mdp(env, gamma)
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max_steps must be >= 1")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    rng = np.random.default_rng(seed)
    q_table = {(state, action): 0.0 for state in env.states for action in env.actions}
    returns: list[float] = []
    for _ in range(episodes):
        state = env.reset()
        total = 0.0
        for _step in range(max_steps):
            action = _epsilon_greedy(env, state, q_table, epsilon, rng)
            transition = env.step(state, action)
            target = transition.reward
            if not transition.done:
                target += gamma * max(
                    q_table[(transition.next_state, next_action)] for next_action in env.actions
                )
            q_table[(state, action)] += alpha * (target - q_table[(state, action)])
            total += transition.reward
            state = transition.next_state
            if transition.done:
                break
        returns.append(total)
    return QResult(q_table, _policy_from_q(env, q_table), returns)


def sarsa(
    env: GridWorld,
    episodes: int = 500,
    alpha: float = 0.1,
    gamma: float = 0.9,
    epsilon: float = 0.1,
    seed: int | None = 0,
    max_steps: int = 100,
) -> QResult:
    _validate_mdp(env, gamma)
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max_steps must be >= 1")
    rng = np.random.default_rng(seed)
    q_table = {(state, action): 0.0 for state in env.states for action in env.actions}
    returns: list[float] = []
    for _ in range(episodes):
        state = env.reset()
        action = _epsilon_greedy(env, state, q_table, epsilon, rng)
        total = 0.0
        for _step in range(max_steps):
            transition = env.step(state, action)
            next_action = (
                _epsilon_greedy(env, transition.next_state, q_table, epsilon, rng)
                if not transition.done
                else None
            )
            target = transition.reward
            if not transition.done and next_action is not None:
                target += gamma * q_table[(transition.next_state, next_action)]
            q_table[(state, action)] += alpha * (target - q_table[(state, action)])
            total += transition.reward
            state = transition.next_state
            if transition.done:
                break
            action = next_action  # type: ignore[assignment]
        returns.append(total)
    return QResult(q_table, _policy_from_q(env, q_table), returns)


def run_policy(
    env: GridWorld,
    policy: dict[tuple[int, int], str],
    max_steps: int = 100,
) -> list[tuple[int, int]]:
    state = env.reset()
    path = [state]
    for _ in range(max_steps):
        if env.is_terminal(state):
            break
        action = policy.get(state, env.actions[0])
        state = env.step(state, action).next_state
        path.append(state)
    return path
