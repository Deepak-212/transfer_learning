"""MLP Q-network with named layers so individual layers can be transferred or frozen.

Layer names (used throughout the transfer code):
    hidden.0, hidden.1, ...   hidden Linear layers (followed by ReLU)
    head                      output Linear layer, one Q-value per action
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int = 4, n_actions: int = 2, hidden_sizes: Sequence[int] = (128, 128)):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)
        sizes = [self.obs_dim, *self.hidden_sizes]
        self.hidden = nn.ModuleList(nn.Linear(i, o) for i, o in zip(sizes[:-1], sizes[1:]))
        self.head = nn.Linear(sizes[-1], self.n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs
        for layer in self.hidden:
            x = F.relu(layer(x))
        return self.head(x)

    # ------------------------------------------------------------------ layer helpers
    def layer_names(self) -> list[str]:
        return [f"hidden.{i}" for i in range(len(self.hidden))] + ["head"]

    def hidden_layer_names(self) -> list[str]:
        return [f"hidden.{i}" for i in range(len(self.hidden))]

    def get_layer(self, name: str) -> nn.Linear:
        if name not in self.layer_names():
            raise KeyError(f"Unknown layer '{name}'. Valid layers: {self.layer_names()}")
        return self.get_submodule(name)

    def architecture(self) -> dict:
        return {"obs_dim": self.obs_dim, "n_actions": self.n_actions, "hidden_sizes": self.hidden_sizes}
