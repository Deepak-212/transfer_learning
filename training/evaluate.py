"""Greedy policy evaluation (used for learning curves, zero-shot tests and final scores)."""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from environments.parametric_cartpole import CartPoleParams, MAX_EPISODE_STEPS, make_cartpole

EVAL_SEED_OFFSET = 1_000_000   # evaluation episodes never share initial states with training


def eval_seed_for(run_seed: int) -> int:
    """Base seed of the fixed evaluation episodes for one run seed.

    Every evaluation of a run (and of every strategy with the same seed) starts from
    the same initial states, so learning-curve points are directly comparable.
    """
    return EVAL_SEED_OFFSET + 1_000 * int(run_seed)


def evaluate_policy(
    agent,
    params: CartPoleParams | None = None,
    n_episodes: int = 10,
    seed: int = EVAL_SEED_OFFSET,
    max_episode_steps: int = MAX_EPISODE_STEPS,
    env: gym.Env | None = None,
) -> dict:
    """Run the agent's greedy policy for ``n_episodes`` and summarise the returns.

    Pass ``env`` to reuse an existing environment (faster inside a training loop);
    otherwise a new one is built from ``params``.
    """
    if env is None:
        env = make_cartpole(params, max_episode_steps=max_episode_steps)
    returns = np.zeros(n_episodes, dtype=np.float64)
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.greedy_action(obs))
            total += reward
            done = terminated or truncated
        returns[i] = total
    return {
        "mean_return": float(returns.mean()),
        "std_return": float(returns.std()),
        "min_return": float(returns.min()),
        "max_return": float(returns.max()),
        "success_rate": float((returns >= max_episode_steps).mean()),
        "returns": returns.tolist(),
    }
