"""Partial (layer-wise) transfer: copy selected layers, re-initialise the rest.

Layer names: "hidden.0", "hidden.1", ..., "head". Presets:
    "first_hidden"  -> hidden.0                      (low-level state features only)
    "all_hidden"    -> every hidden layer            (all features, new Q-value head)
    "head"          -> head only                     (rarely useful; a sanity check)
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from agents.dqn import DQNAgent, DQNConfig
from agents.q_network import QNetwork
from transfer.full_transfer import check_compatible, load_source

LAYER_PRESETS = ("first_hidden", "all_hidden", "head")


def resolve_layers(net: QNetwork, layers: str | Iterable[str]) -> list[str]:
    """Expand a preset name or a list of layer names into concrete layer names."""
    if isinstance(layers, str):
        if layers == "first_hidden":
            return ["hidden.0"]
        if layers == "all_hidden":
            return net.hidden_layer_names()
        if layers == "head":
            return ["head"]
        layers = [layers]
    names = list(layers)
    for name in names:
        net.get_layer(name)   # raises KeyError for unknown names
    return names


def partial_transfer(
    source: DQNAgent | dict | str | Path,
    layers: str | Iterable[str],
    seed: int,
    config: DQNConfig | None = None,
    freeze: bool = False,
) -> DQNAgent:
    """New agent with ``layers`` copied from the source; all other layers keep the
    agent's own random initialisation (which depends only on ``seed``, so a scratch
    agent with the same seed has identical weights in the re-initialised layers).

    With ``freeze=True`` the copied layers are excluded from gradient updates.
    """
    src = load_source(source)
    config = config or src.config
    check_compatible(src, config)
    agent = DQNAgent(src.obs_dim, src.n_actions, config, seed)
    names = resolve_layers(agent.q_net, layers)
    for name in names:
        agent.q_net.get_layer(name).load_state_dict(src.q_net.get_layer(name).state_dict())
    agent.sync_target()
    if freeze:
        agent.freeze_layers(names)       # also rebuilds the optimiser
    else:
        agent.rebuild_optimizer()
    return agent
