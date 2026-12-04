"""Fixed evaluation protocol for every Atari experiment.

- full games: no life-loss episodes, raw (unclipped) game score
- epsilon-greedy with a small fixed epsilon (configs.EVAL_EPSILON, the usual Atari
  setting; a fully greedy agent can get stuck)
- fixed evaluation seeds, separate from training seeds
- games capped at configs.EVAL_MAX_FRAMES (pilot: 108k frames = 30 min; overnight: 18k = 5 min,
  as in the Nature DQN evaluation; Freeway games always end at 8,192 frames)

Command line, evaluate a saved model on any configuration:
    python -m atari.evaluate --model atari/checkpoints/A1_seed0/final.zip --config FREEWAY_HARD --episodes 10
"""
import argparse
import time

import numpy as np
from stable_baselines3 import DQN

from atari import configs
from atari.envs import make_env


def evaluate_model(model, cfg: dict, n_episodes: int, seed: int = 0, epsilon: float | None = None) -> dict:
    """Play `n_episodes` full games and summarise the scores. epsilon=None uses
    configs.EVAL_EPSILON (0.05 for pilot budgets, 0.0 = deterministic for overnight ones)."""
    epsilon = configs.EVAL_EPSILON if epsilon is None else epsilon
    venv = make_env(cfg, seed=configs.EVAL_SEED_OFFSET + seed, training=False, max_frames=configs.EVAL_MAX_FRAMES)
    rng = np.random.default_rng(configs.EVAL_SEED_OFFSET + seed)
    obs = venv.reset()
    scores, lengths, t0 = [], [], time.time()
    while len(scores) < n_episodes:
        action, _ = model.predict(obs, deterministic=True)       # greedy w.r.t. Q-values
        if rng.random() < epsilon:
            action = np.array([venv.action_space.sample()])
        obs, _, dones, infos = venv.step(action)
        if dones[0] and "episode" in infos[0]:                     # Monitor: a full game ended
            scores.append(float(infos[0]["episode"]["r"]))
            lengths.append(int(infos[0]["episode"]["l"]))
    venv.close()
    return {
        "eval_config": cfg["name"],
        "mean_score": float(np.mean(scores)),
        "std_score": float(np.std(scores)),
        "min_score": float(np.min(scores)),
        "max_score": float(np.max(scores)),
        "mean_length": float(np.mean(lengths)),
        "n_episodes": n_episodes,
        "eval_epsilon": epsilon,
        "eval_max_frames": configs.EVAL_MAX_FRAMES,
        "eval_time_s": time.time() - t0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True, help="name of a config in atari/configs.py, e.g. FREEWAY_HARD")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(evaluate_model(DQN.load(a.model, device="cpu"), getattr(configs, a.config), a.episodes, a.seed))
