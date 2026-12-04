"""Train a source DQN and save it as a checkpoint for later transfer.

Example (from the project root):
    python -m training.train_source --seed 0 --steps 60000 --out checkpoints/source/nominal_seed0.pt
    python -m training.train_source --seed 0 --length 1.0 --out checkpoints/source/long_pole_seed0.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from agents.dqn import DQNAgent, DQNConfig
from environments.parametric_cartpole import CartPoleParams, NOMINAL_PARAMS
from training.loop import TaskSampler, TrainingResult, run_dqn, set_global_seed


def train_source(
    source_params: CartPoleParams = NOMINAL_PARAMS,
    seed: int = 0,
    total_steps: int = 60_000,
    config: DQNConfig | None = None,
    eval_every: int = 2_000,
    eval_episodes: int = 10,
    checkpoint_path: str | Path | None = None,
    save_buffer: bool = True,
    use_best: bool = True,
    task_sampler: TaskSampler | None = None,
    extra_metadata: dict | None = None,
    verbose: bool = False,
) -> tuple[DQNAgent, TrainingResult]:
    """Train a DQN on ``source_params`` (or on a task sampler) and optionally save it.

    DQN on CartPole often reaches 500 and then temporarily collapses. With
    ``use_best=True`` the returned agent and checkpoint hold the weights from the best
    evaluation (ties -> latest), which is the usual way to pick a source policy.
    The replay buffer saved alongside it holds the most recent source experience.
    """
    set_global_seed(seed)
    agent = DQNAgent(4, 2, config or DQNConfig(), seed)
    result = run_dqn(agent, source_params, total_steps, seed=seed, eval_every=eval_every,
                     eval_episodes=eval_episodes, task_sampler=task_sampler, track_best=True,
                     verbose=verbose)
    final_eval = float(result.curve["eval_return"].iloc[-1])
    if use_best and result.best_state is not None:
        agent.q_net.load_state_dict(result.best_state)
        agent.sync_target()

    if checkpoint_path is not None:
        meta = {
            "source_params": source_params.to_dict(),
            "train_steps": total_steps,
            "best_eval": result.best_eval,
            "best_step": result.best_step,
            "final_eval": final_eval,
            "weights": "best" if use_best else "final",
            **(extra_metadata or {}),
        }
        agent.save(checkpoint_path, include_buffer=save_buffer, extra=meta)
        result.curve.assign(seed=seed).to_csv(Path(checkpoint_path).with_suffix(".curve.csv"), index=False)
    return agent, result


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a source DQN on a parametric CartPole.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--masscart", type=float, default=NOMINAL_PARAMS.masscart)
    p.add_argument("--masspole", type=float, default=NOMINAL_PARAMS.masspole)
    p.add_argument("--length", type=float, default=NOMINAL_PARAMS.length, help="pole HALF-length")
    p.add_argument("--force_mag", type=float, default=NOMINAL_PARAMS.force_mag)
    p.add_argument("--out", type=str, default="checkpoints/source/nominal_seed0.pt")
    return p.parse_args()


if __name__ == "__main__":
    from training.loop import configure_torch

    args = _parse_args()
    configure_torch(1)
    params = CartPoleParams(args.masscart, args.masspole, args.length, args.force_mag)
    _, res = train_source(params, seed=args.seed, total_steps=args.steps, checkpoint_path=args.out, verbose=True)
    print(f"Saved {args.out} | best eval {res.best_eval:.1f} at step {res.best_step} | {res.wall_time_s:.0f}s")
