"""Full transfer: copy every weight of the source Q-network into a new target agent."""
from __future__ import annotations

from pathlib import Path

from agents.dqn import DQNAgent, DQNConfig


def load_source(source: DQNAgent | dict | str | Path, load_buffer: bool = False) -> DQNAgent:
    """Accept a live agent, a checkpoint dict, or a checkpoint path."""
    if isinstance(source, DQNAgent):
        return source
    return DQNAgent.from_checkpoint(source, load_buffer=load_buffer)


def check_compatible(source: DQNAgent, config: DQNConfig) -> None:
    if tuple(source.config.hidden_sizes) != tuple(config.hidden_sizes):
        raise ValueError(f"Architecture mismatch: source hidden_sizes={source.config.hidden_sizes}, "
                         f"target config hidden_sizes={config.hidden_sizes}")


def full_transfer(source: DQNAgent | dict | str | Path, seed: int, config: DQNConfig | None = None) -> DQNAgent:
    """New agent whose online and target networks start as exact copies of the source.

    Not transferred: optimiser state (fresh Adam), replay buffer (empty) and step
    counters (exploration restarts from the target config's ``eps_start``).
    """
    src = load_source(source)
    config = config or src.config
    check_compatible(src, config)
    agent = DQNAgent(src.obs_dim, src.n_actions, config, seed)
    agent.q_net.load_state_dict(src.q_net.state_dict())
    agent.sync_target()
    agent.rebuild_optimizer()
    return agent
