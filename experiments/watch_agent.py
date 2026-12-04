"""Watch trained policies balance the pole: a live window, a GIF, or a side-by-side GIF.

A policy can be given as
    a checkpoint path         checkpoints/source/nominal_seed0.pt
    "source"                  the nominal source policy for --seed
    "random"                  an untrained network
    a strategy name           the fine-tuned agent saved for (--target, strategy, --seed),
                              e.g. "scratch", "full", "partial_all_hidden", "curriculum_fixed"

Examples (from the project root):
    # live pygame window (local machine with a display)
    python -m experiments.watch_agent source --target length_x4
    # same thing saved as a GIF (works anywhere, including Colab)
    python -m experiments.watch_agent source --target length_x4 --gif results/videos/zero_shot.gif
    # scratch vs transfer after fine-tuning, side by side on the same initial state
    python -m experiments.watch_agent scratch full --target length_x4 --seed 0 --gif results/videos/compare.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agents.dqn import DQNAgent
from environments.parametric_cartpole import CartPoleParams, MAX_EPISODE_STEPS, make_cartpole
from experiments.environment_configs import spec_from_name


def load_policy(policy: str, root: Path = Path("."), target: str = "nominal", seed: int = 0) -> DQNAgent:
    """Resolve a policy name or checkpoint path to an agent (see module docstring)."""
    root = Path(root)
    path = Path(policy)
    if path.suffix == ".pt" and path.exists():
        return DQNAgent.from_checkpoint(path)
    if policy == "random":
        return DQNAgent(4, 2, seed=seed)
    if policy == "source":
        path = root / "checkpoints" / "source" / f"nominal_seed{seed}.pt"
    else:
        path = root / "checkpoints" / "target" / f"{target}__{policy}__seed{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {path}. Run the matching phase first (fine-tuned agents are saved when "
            f"the preset has save_target_checkpoints=True).")
    return DQNAgent.from_checkpoint(path)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)       # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def rollout_frames(agent: DQNAgent, params: CartPoleParams, seed: int = 0, label: str = "",
                   max_steps: int = MAX_EPISODE_STEPS, scale: float = 0.6) -> tuple[list[np.ndarray], float]:
    """Run one greedy episode and return annotated RGB frames and the episode return."""
    env = make_cartpole(params, max_episode_steps=max_steps, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)
    frames, total, done, step = [], 0.0, False, 0
    font = _font(15)

    def snap(status: str = "") -> None:
        scene = Image.fromarray(env.render())
        scene = scene.resize((int(scene.width * scale), int(scene.height * scale)))
        img = Image.new("RGB", (scene.width, scene.height + 46), (255, 255, 255))   # header strip for text
        img.paste(scene, (0, 46))
        draw = ImageDraw.Draw(img)
        draw.text((8, 4), label, fill=(20, 20, 20), font=font)
        draw.text((8, 24), f"step {step:3d}   return {total:3.0f}", fill=(90, 90, 90), font=font)
        if status:
            draw.text((scene.width - 8, 24), status, anchor="ra",
                      fill=(200, 40, 40) if "fell" in status else (0, 120, 0), font=font)
        frames.append(np.asarray(img))

    snap()
    while not done:
        obs, reward, terminated, truncated, _ = env.step(agent.greedy_action(obs))
        total += reward
        step += 1
        done = terminated or truncated
        snap(("pole fell / cart out" if terminated else "balanced the full 500 steps") if done else "")
    env.close()
    return frames, total


def side_by_side(frame_lists: list[list[np.ndarray]], gap: int = 6) -> list[np.ndarray]:
    """Tile episodes horizontally; finished episodes hold their last frame."""
    n = max(len(f) for f in frame_lists)
    h = max(f[0].shape[0] for f in frame_lists)
    out = []
    for t in range(n):
        tiles = []
        for frames in frame_lists:
            fr = frames[min(t, len(frames) - 1)]
            pad = np.full((h, fr.shape[1] + gap, 3), 255, dtype=np.uint8)
            pad[: fr.shape[0], : fr.shape[1]] = fr
            tiles.append(pad)
        out.append(np.concatenate(tiles, axis=1))
    return out


def save_gif(frames: list[np.ndarray], path: str | Path, fps: int = 25, every: int = 2) -> Path:
    """Save frames as a looping GIF. ``every=2`` keeps every 2nd frame (CartPole runs at 50 Hz)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(f) for f in frames[::every]]
    imgs += [imgs[-1]] * fps            # hold the final frame for ~1 s
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return path


def compare_gif(runs: list[tuple[str, DQNAgent, CartPoleParams]], path: str | Path,
                seed: int = 0) -> tuple[Path, dict[str, float]]:
    """Play each (label, agent, task) from the same initial state and tile them in one GIF.

    Same policy on different tasks shows zero-shot transfer; different policies on one
    task shows what each strategy learned. Returns the GIF path and each episode return.
    """
    lists, returns = [], {}
    for label, agent, params in runs:
        frames, ret = rollout_frames(agent, params, seed=seed, label=label)
        lists.append(frames)
        returns[label] = ret
    return save_gif(side_by_side(lists), path), returns


def watch_live(agent: DQNAgent, params: CartPoleParams, episodes: int = 3, seed: int = 0) -> list[float]:
    """Open a pygame window and play ``episodes`` greedy episodes in real time."""
    env = make_cartpole(params, render_mode="human")
    returns = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, _ = env.step(agent.greedy_action(obs))
            total += reward
            done = terminated or truncated
        returns.append(total)
        print(f"episode {ep + 1}: return {total:.0f}")
    env.close()
    return returns


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Watch CartPole policies (live window or GIF).")
    p.add_argument("policies", nargs="+", help='checkpoint path, "source", "random" or a strategy name')
    p.add_argument("--target", default="nominal", help='task to run on, e.g. "length_x4" (default: nominal)')
    p.add_argument("--seed", type=int, default=0, help="run seed (selects checkpoints and the initial state)")
    p.add_argument("--episodes", type=int, default=3, help="episodes per policy in the live window")
    p.add_argument("--gif", default=None, help="save a GIF here instead of opening a window")
    p.add_argument("--root", default=".")
    args = p.parse_args()

    params = spec_from_name(args.target).params
    agents = {name: load_policy(name, Path(args.root), args.target, args.seed) for name in args.policies}
    if args.gif:
        runs = [(f"{args.target} | {name}", agent, params) for name, agent in agents.items()]
        out, rets = compare_gif(runs, args.gif, seed=args.seed)
        print(f"Saved {out} | returns: " + ", ".join(f"{k} {v:.0f}" for k, v in rets.items()))
    else:
        for name, agent in agents.items():
            print(f"--- {name} on {args.target} (close the window or wait for the episodes to end)")
            watch_live(agent, params, episodes=args.episodes, seed=args.seed)
