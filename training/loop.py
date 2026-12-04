"""Shared training loop used by source training, target fine-tuning and curricula."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch

from environments.parametric_cartpole import CartPoleParams, MAX_EPISODE_STEPS, make_cartpole
from training.evaluate import eval_seed_for, evaluate_policy

# A task sampler picks the physical parameters for the next episode:
#   sampler(episode_index, env_step, last_episode_return) -> CartPoleParams
TaskSampler = Callable[[int, int, Optional[float]], CartPoleParams]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def configure_torch(num_threads: int = 1) -> None:
    """Small MLPs run fastest (and most reproducibly) single-threaded on CPU."""
    torch.set_num_threads(num_threads)


@dataclass
class TrainingResult:
    curve: pd.DataFrame                 # one row per evaluation point
    episodes: pd.DataFrame              # one row per training episode
    best_eval: float = float("-inf")
    best_step: int = -1
    best_state: Optional[dict] = None   # q_net state_dict at the best evaluation
    wall_time_s: float = 0.0
    info: dict = field(default_factory=dict)


def run_dqn(
    agent,
    params: CartPoleParams,
    total_steps: int,
    *,
    seed: int,
    eval_params: CartPoleParams | None = None,
    eval_every: int = 1_000,
    eval_episodes: int = 10,
    eval_at_start: bool = True,
    max_episode_steps: int = MAX_EPISODE_STEPS,
    task_sampler: TaskSampler | None = None,
    track_best: bool = False,
    verbose: bool = False,
) -> TrainingResult:
    """Train ``agent`` for ``total_steps`` environment steps.

    The greedy policy is evaluated every ``eval_every`` steps (and at step 0 if
    ``eval_at_start``) on ``eval_params`` (defaults to ``params``) using a fixed set of
    evaluation episodes. With ``task_sampler`` the training parameters may change at
    every episode boundary (used for multi-task / curriculum source training).
    """
    t0 = time.time()
    eval_params = eval_params or params
    env = make_cartpole(params, max_episode_steps=max_episode_steps)
    env.action_space.seed(seed)
    eval_env = make_cartpole(eval_params, max_episode_steps=max_episode_steps)
    eval_seed = eval_seed_for(seed)

    curve: list[dict] = []
    episodes: list[dict] = []
    result = TrainingResult(curve=pd.DataFrame(), episodes=pd.DataFrame())
    recent_losses: list[float] = []

    def do_eval(step: int) -> None:
        ev = evaluate_policy(agent, n_episodes=eval_episodes, seed=eval_seed, env=eval_env)
        recent = [e["return"] for e in episodes[-10:]]
        curve.append({
            "step": step,
            "eval_return": ev["mean_return"],
            "eval_std": ev["std_return"],
            "eval_success": ev["success_rate"],
            "train_return_last10": float(np.mean(recent)) if recent else np.nan,
            "episodes": len(episodes),
            "epsilon": agent.epsilon(),
            "loss": float(np.mean(recent_losses)) if recent_losses else np.nan,
        })
        recent_losses.clear()
        if track_best and ev["mean_return"] >= result.best_eval:   # ties -> keep the later one
            result.best_eval, result.best_step = ev["mean_return"], step
            result.best_state = copy.deepcopy(agent.q_net.state_dict())
        if verbose:
            print(f"  step {step:>7d} | eval {ev['mean_return']:6.1f} | eps {agent.epsilon():.3f}"
                  f" | episodes {len(episodes)}")

    if eval_at_start:
        do_eval(0)

    episode_idx, last_return = 0, None
    if task_sampler is not None:
        env.unwrapped.set_params(task_sampler(episode_idx, 0, last_return))
    obs, _ = env.reset(seed=seed)
    ep_return, ep_len = 0.0, 0

    for t in range(1, total_steps + 1):
        action = agent.act(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        loss = agent.observe(obs, action, reward, next_obs, terminated)
        if loss is not None:
            recent_losses.append(loss)
        obs = next_obs
        ep_return += reward
        ep_len += 1

        if terminated or truncated:
            p = env.unwrapped.get_params()
            episodes.append({"episode": episode_idx, "end_step": t, "return": ep_return, "length": ep_len,
                             **{f"task_{k}": v for k, v in p.to_dict().items()}})
            last_return = ep_return
            episode_idx += 1
            if task_sampler is not None:
                env.unwrapped.set_params(task_sampler(episode_idx, t, last_return))
            obs, _ = env.reset()
            ep_return, ep_len = 0.0, 0

        if eval_every and t % eval_every == 0:
            do_eval(t)

    if eval_every and total_steps % eval_every != 0:
        do_eval(total_steps)

    env.close()
    eval_env.close()
    result.curve = pd.DataFrame(curve)
    result.episodes = pd.DataFrame(episodes)
    result.wall_time_s = time.time() - t0
    return result
