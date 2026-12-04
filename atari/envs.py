"""Atari environment construction (Gymnasium + ALE + Stable-Baselines3 wrappers).

One function builds every environment used in the experiments:

    ALE/<Game>-v5 (raw emulator, frameskip=1, sticky actions 0.25, minimal action set)
      -> Monitor              records the TRUE game score and length of each full game
      -> AtariWrapper (SB3)   no-op reset, frame skip 4 + max-pool, [life-loss episodes],
                              FIRE on reset, grayscale 84x84, [reward clipping]
      -> VecFrameStack(4)     observation = last 4 frames, shape (84, 84, 4)

The parts in [ ] are switched on for training only. SB3's DQN then transposes the
observation to (4, 84, 84) for the CNN.

Run `python -m atari.envs` to print the spaces of all games and re-check the
Freeway configurations.
"""
import gymnasium as gym
import ale_py
import numpy as np
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack

gym.register_envs(ale_py)   # makes the "ALE/..." ids available to gym.make


def make_env(cfg: dict, seed: int, training: bool = True, monitor_dir: str | None = None,
             max_frames: int = 4 * 27_000):
    """Vectorised (1 env) Atari environment for one game configuration.
    max_frames: game length cap in emulator frames (default 108k = 30 min of play)."""
    env_kwargs = {
        "frameskip": 1,                     # AtariWrapper does the frame skipping
        "repeat_action_probability": 0.25,  # ALE v5 default "sticky actions"
        "full_action_space": False,         # the game's own minimal action set
        "max_num_frames_per_episode": max_frames,
    }
    if cfg.get("mode") is not None:
        env_kwargs["mode"] = cfg["mode"]
    if cfg.get("difficulty") is not None:
        env_kwargs["difficulty"] = cfg["difficulty"]
    wrapper_kwargs = {
        "frame_skip": 4,
        "screen_size": 84,
        "terminal_on_life_loss": training,  # training: a lost life ends the episode
        "clip_reward": training,            # training: rewards clipped to -1/0/+1
    }
    venv = make_atari_env(f"ALE/{cfg['game']}-v5", n_envs=1, seed=seed, monitor_dir=monitor_dir,
                          env_kwargs=env_kwargs, wrapper_kwargs=wrapper_kwargs)
    return VecFrameStack(venv, n_stack=4)


def ale_envs(vec_env):
    """The raw ALE environments inside a (wrapped) vectorised env."""
    return [e.unwrapped for e in vec_env.unwrapped.envs]


def set_flavour(vec_env, mode: int, difficulty: int) -> None:
    """Change Freeway's mode/difficulty in a running env. ALE applies it at the next
    game reset, i.e. from the next episode on."""
    for env in ale_envs(vec_env):
        env._game_mode, env._game_difficulty = mode, difficulty   # kept if the env is re-seeded
        env.ale.setMode(mode)
        env.ale.setDifficulty(difficulty)


def describe(cfg: dict) -> dict:
    """Spaces and settings of one configuration (used for compatibility checks)."""
    venv = make_env(cfg, seed=0, training=False)
    raw = ale_envs(venv)[0]
    info = {
        "config": cfg["name"],
        "obs_shape": tuple(venv.observation_space.shape),
        "n_actions": int(venv.action_space.n),
        "actions": list(raw.get_action_meanings()),
        "mode": raw._game_mode,              # None = the game's default
        "difficulty": raw._game_difficulty,
        "available_modes": [int(m) for m in raw.ale.getAvailableModes()],
        "available_difficulties": [int(d) for d in raw.ale.getAvailableDifficulties()],
    }
    venv.close()
    return info


def always_up_score(cfg: dict, seeds=(0, 1, 2, 3, 4)) -> float:
    """Freeway sanity check: mean score of a policy that only presses UP (action 1)."""
    scores = []
    for s in seeds:
        venv = make_env(cfg, seed=s, training=False)
        venv.reset()
        while True:
            _, _, dones, infos = venv.step(np.array([1]))
            if dones[0] and "episode" in infos[0]:
                scores.append(infos[0]["episode"]["r"])
                break
        venv.close()
    return float(np.mean(scores))


if __name__ == "__main__":
    from atari.configs import AIR_RAID, CARNIVAL, DEMON_ATTACK, FREEWAY_EASY, FREEWAY_HARD, FREEWAY_MEDIUM

    for cfg in (FREEWAY_EASY, FREEWAY_MEDIUM, FREEWAY_HARD, AIR_RAID, CARNIVAL, DEMON_ATTACK):
        print(describe(cfg))
    print("\nFreeway 'always UP' scores (5 seeds):")
    for cfg in (FREEWAY_EASY, FREEWAY_MEDIUM, FREEWAY_HARD):
        print(f"  {cfg['name']:24s} {always_up_score(cfg):5.1f}")
