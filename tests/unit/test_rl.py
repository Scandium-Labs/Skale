"""Tabular reinforcement-learning foundations (1.4.0)."""

from __future__ import annotations

import pytest

from research_workbench.rl import (
    GridWorld,
    policy_iteration,
    q_learning,
    run_policy,
    sarsa,
    value_iteration,
)


def test_gridworld_transitions_and_obstacles():
    env = GridWorld(3, 3, obstacles=((1, 1),))
    assert env.step((0, 0), "right").next_state == (0, 1)
    assert env.step((0, 0), "up").next_state == (0, 0)
    assert env.step((0, 1), "down").next_state == (0, 1)  # obstacle
    result = env.step((2, 1), "right")
    assert result.next_state == (2, 2)
    assert result.done
    with pytest.raises(ValueError):
        env.step((0, 0), "jump")


def test_value_and_policy_iteration_agree_and_reach_goal():
    env = GridWorld(3, 3)
    values = value_iteration(env, gamma=0.9)
    policy = policy_iteration(env, gamma=0.9)
    assert values.converged
    assert policy.converged
    assert values.values[(0, 0)] == pytest.approx(policy.values[(0, 0)], abs=1e-6)
    path = run_policy(env, values.policy)
    assert path[-1] == env.goal
    assert path[0] == env.start


def test_q_learning_reaches_goal():
    env = GridWorld(3, 3)
    result = q_learning(env, episodes=300, alpha=0.2, gamma=0.9, epsilon=0.2, seed=1)
    path = run_policy(env, result.policy)
    assert path[-1] == env.goal
    assert len(path) <= 6
    assert len(result.episode_returns) == 300


def test_sarsa_reaches_goal():
    env = GridWorld(3, 3)
    result = sarsa(env, episodes=400, alpha=0.2, gamma=0.9, epsilon=0.2, seed=1)
    path = run_policy(env, result.policy)
    assert path[-1] == env.goal


def test_rl_validation():
    env = GridWorld(3, 3)
    with pytest.raises(ValueError):
        value_iteration(env, gamma=1.0)
    with pytest.raises(ValueError):
        q_learning(env, episodes=0)
    with pytest.raises(ValueError):
        q_learning(env, alpha=0)
