"""Tabular RL demo: value iteration and Q-learning on a grid world."""

from __future__ import annotations

from research_workbench.rl import GridWorld, q_learning, run_policy, value_iteration


def main() -> None:
    env = GridWorld(4, 4, obstacles=((1, 1), (2, 2)), step_reward=-1.0, goal_reward=0.0)
    values = value_iteration(env, gamma=0.95)
    print(f"value iteration converged: {values.converged} in {values.iterations} steps")
    print("value at start:", round(values.values[env.start], 3))
    print("optimal policy path:", run_policy(env, values.policy))

    learned = q_learning(env, episodes=600, alpha=0.2, gamma=0.95, epsilon=0.2, seed=2)
    print("greedy Q policy path:", run_policy(env, learned.policy))
    print(
        "mean return first 50 / last 50:",
        round(sum(learned.episode_returns[:50]) / 50, 3),
        round(sum(learned.episode_returns[-50:]) / 50, 3),
    )


if __name__ == "__main__":
    main()
