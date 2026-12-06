# Tabular reinforcement-learning foundations

This is an educational tabular RL module, not deep RL.

## Grid world

```python
from research_workbench.rl import GridWorld

env = GridWorld(
    4, 4,
    obstacles=((1, 1), (2, 2)),
    step_reward=-1.0,
    goal_reward=0.0,
)
state = env.reset()
transition = env.step(state, "right")
```

The environment is deterministic. Walls and obstacles keep the agent in place;
entering the goal terminates the episode.

## Value and policy iteration

```python
from research_workbench.rl import value_iteration, policy_iteration

values = value_iteration(env, gamma=0.95)
policy = policy_iteration(env, gamma=0.95)
```

Value iteration applies the Bellman optimality backup until the maximum change is
below `theta`. Policy iteration alternates policy evaluation and improvement.
Both return value and policy dictionaries plus convergence metadata.

## Q-learning and SARSA

```python
from research_workbench.rl import q_learning, sarsa, run_policy

learned = q_learning(
    env, episodes=600, alpha=0.2, gamma=0.95, epsilon=0.2, seed=2
)
path = run_policy(env, learned.policy)
```

- Q-learning uses the off-policy max backup.
- SARSA uses the next chosen action (on-policy).
- Exploration is epsilon-greedy.
- `episode_returns` records training returns.
- `run_policy` follows a greedy policy for inspection.

## Scope

- Finite deterministic grid worlds only.
- Tabular values; no function approximation.
- No replay buffers, target networks, deep RL or continuous actions.
- Results depend on seed and exploration schedule; tabular convergence is not a
  claim about deep RL.
