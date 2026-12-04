"""Transfer strategies and budgeted fine-tuning on a target task.

Each strategy decides how the target agent is initialised from a source checkpoint.
All strategies are then fine-tuned with the same DQN config, exploration schedule and
target budget, so differences come from the initialisation alone (unless a strategy
deliberately changes one of them as an ablation).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agents.dqn import DQNAgent, DQNConfig
from environments.parametric_cartpole import CartPoleParams
from training.loop import TrainingResult
from training.train_target import train_target
from transfer.full_transfer import full_transfer, load_source
from transfer.partial_transfer import partial_transfer


@dataclass(frozen=True)
class TransferStrategy:
    name: str
    kind: str                           # "scratch" | "full" | "partial"
    layers: str | tuple = ()            # partial only: preset name or layer names
    freeze: bool = False                # partial only: freeze the copied layers
    eps_start: float | None = None      # override the initial exploration rate
    keep_source_buffer: bool = False    # pre-fill the replay buffer with source experience
    description: str = ""


STRATEGIES: dict[str, TransferStrategy] = {s.name: s for s in [
    # ---- core comparisons ------------------------------------------------------------
    TransferStrategy("scratch", "scratch",
                     description="Random initialisation (baseline)."),
    TransferStrategy("full", "full",
                     description="All source weights copied, then fine-tuned."),
    TransferStrategy("partial_first_hidden", "partial", layers="first_hidden",
                     description="Only the first hidden layer copied; later layers re-initialised."),
    TransferStrategy("partial_all_hidden", "partial", layers="all_hidden",
                     description="All hidden layers copied; Q-value head re-initialised."),
    TransferStrategy("partial_all_hidden_frozen", "partial", layers="all_hidden", freeze=True,
                     description="Hidden layers copied and frozen; only the head is trained."),
    # ---- ablations on how fine-tuning starts ---------------------------------------
    TransferStrategy("full_low_eps", "full", eps_start=0.1,
                     description="Full transfer, exploration starts at 0.1 instead of 1.0."),
    TransferStrategy("full_keep_buffer", "full", keep_source_buffer=True,
                     description="Full transfer, replay buffer pre-filled with source transitions."),
]}


def get_strategy(strategy: str | TransferStrategy) -> TransferStrategy:
    if isinstance(strategy, TransferStrategy):
        return strategy
    if strategy not in STRATEGIES:
        raise KeyError(f"Unknown strategy '{strategy}'. Available: {list(STRATEGIES)}")
    return STRATEGIES[strategy]


def build_target_agent(
    strategy: str | TransferStrategy,
    source: DQNAgent | dict | str | Path | None,
    seed: int,
    config: DQNConfig | None = None,
) -> DQNAgent:
    """Create the initial target agent for one strategy."""
    strategy = get_strategy(strategy)
    config = config or DQNConfig()
    if strategy.eps_start is not None:
        config = config.updated(eps_start=strategy.eps_start)

    if strategy.kind == "scratch":
        return DQNAgent(4, 2, config, seed)
    if source is None:
        raise ValueError(f"Strategy '{strategy.name}' needs a source checkpoint")

    src = load_source(source, load_buffer=strategy.keep_source_buffer)
    if strategy.kind == "full":
        agent = full_transfer(src, seed, config)
    elif strategy.kind == "partial":
        agent = partial_transfer(src, strategy.layers, seed, config, freeze=strategy.freeze)
    else:
        raise ValueError(f"Unknown strategy kind '{strategy.kind}'")

    if strategy.keep_source_buffer:
        if len(src.buffer) == 0:
            raise ValueError("keep_source_buffer=True but the source checkpoint has no replay buffer "
                             "(train the source with save_buffer=True)")
        agent.buffer.load_state_dict(src.buffer.state_dict())
    return agent


def finetune(
    strategy: str | TransferStrategy,
    source: DQNAgent | dict | str | Path | None,
    target_params: CartPoleParams,
    budget: int,
    seed: int,
    config: DQNConfig | None = None,
    eval_every: int = 1_000,
    eval_episodes: int = 10,
    checkpoint_path: str | Path | None = None,
    verbose: bool = False,
) -> TrainingResult:
    """Initialise with ``strategy`` and fine-tune on the target for ``budget`` steps.

    With ``checkpoint_path`` the final fine-tuned weights are saved (no replay buffer),
    e.g. to replay the policy later with ``experiments/watch_agent.py``.
    """
    strategy = get_strategy(strategy)
    agent = build_target_agent(strategy, source, seed, config)
    result = train_target(agent, target_params, budget, seed, eval_every=eval_every,
                          eval_episodes=eval_episodes, verbose=verbose)
    result.curve.insert(0, "strategy", strategy.name)
    result.info["strategy"] = strategy.name
    if checkpoint_path is not None:
        agent.save(checkpoint_path, extra={"strategy": strategy.name, "target_params": target_params.to_dict(),
                                           "budget": budget, "final_eval": float(result.curve["eval_return"].iloc[-1])})
    return result
