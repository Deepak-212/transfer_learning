"""Deep Q-Network agent written from scratch in PyTorch.

Components: MLP Q-network, separate target network, uniform replay buffer,
linearly decaying epsilon-greedy exploration, Huber (or MSE) TD loss, gradient
clipping, and optional Double-DQN targets.

The agent counts its own environment steps (``env_steps``). The epsilon schedule,
the learning-start warm-up and the target-network updates all run off this
counter, so a transferred agent starts its target-task schedule from zero exactly
like a fresh agent does.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from agents.q_network import QNetwork
from agents.replay_buffer import ReplayBuffer


@dataclass(frozen=True)
class DQNConfig:
    """DQN hyperparameters.

    Defaults were picked by a small pilot on nominal CartPole-v1 (3 seeds, 50k steps)
    as the most stable of several standard settings (vanilla DQN with hard target
    updates, the RL-Zoo CartPole setting, and this one). Tune once, then freeze them
    for every experiment so that differences come from the transfer strategy.
    """
    hidden_sizes: tuple = (256, 256)
    gamma: float = 0.99
    lr: float = 3e-4
    batch_size: int = 128
    buffer_size: int = 100_000
    learning_starts: int = 1_000        # env steps collected before the first gradient update
    train_freq: int = 2                 # env steps between gradient updates
    gradient_steps: int = 1             # gradient updates each time training happens
    target_update_interval: int = 1     # env steps between target-network updates
    tau: float = 0.005                  # 1.0 = hard copy; <1.0 = Polyak averaging
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000       # linear decay length in env steps
    max_grad_norm: float = 10.0
    double_dqn: bool = True
    loss: str = "huber"                 # "huber" or "mse"
    device: str = "cpu"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DQNConfig":
        valid = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in valid}
        if "hidden_sizes" in kwargs:
            kwargs["hidden_sizes"] = tuple(kwargs["hidden_sizes"])
        return cls(**kwargs)

    def updated(self, **changes) -> "DQNConfig":
        return replace(self, **changes)


class DQNAgent:
    def __init__(self, obs_dim: int = 4, n_actions: int = 2, config: DQNConfig | None = None, seed: int = 0):
        self.config = config or DQNConfig()
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.seed = int(seed)
        self.device = torch.device(self.config.device)

        # Seed here so the initial weights depend only on `seed`, not on whatever ran before.
        torch.manual_seed(self.seed)
        self.q_net = QNetwork(obs_dim, n_actions, self.config.hidden_sizes).to(self.device)
        self.target_net = copy.deepcopy(self.q_net).eval()
        for p in self.target_net.parameters():
            p.requires_grad_(False)

        self.buffer = ReplayBuffer(self.config.buffer_size, obs_dim, seed=self.seed)
        self.rng = np.random.default_rng(self.seed + 7_919)   # exploration RNG
        self.frozen_layers: set[str] = set()
        self.env_steps = 0
        self.grad_updates = 0
        self.rebuild_optimizer()

    # ------------------------------------------------------------------ acting
    def epsilon(self) -> float:
        c = self.config
        frac = min(1.0, self.env_steps / max(1, c.eps_decay_steps))
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    @torch.no_grad()
    def q_values(self, obs) -> np.ndarray:
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return self.q_net(x).cpu().numpy()

    @torch.no_grad()
    def greedy_action(self, obs) -> int:
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device).unsqueeze(0)
        return int(self.q_net(x).argmax(dim=1).item())

    def act(self, obs, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon():
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(obs)

    # ------------------------------------------------------------------ learning
    def observe(self, obs, action: int, reward: float, next_obs, terminated: bool) -> float | None:
        """Store one transition, advance the step counter and train on schedule.

        Returns the last TD loss if a gradient update happened, otherwise None.
        """
        c = self.config
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.env_steps += 1
        loss = None
        if self.env_steps >= c.learning_starts and self.env_steps % c.train_freq == 0:
            for _ in range(c.gradient_steps):
                loss = self.update()
        if self.env_steps % c.target_update_interval == 0:
            self.update_target()
        return loss

    def update(self) -> float:
        c = self.config
        batch = self.buffer.sample(c.batch_size)
        obs = torch.as_tensor(batch["obs"], device=self.device)
        actions = torch.as_tensor(batch["actions"], device=self.device)
        rewards = torch.as_tensor(batch["rewards"], device=self.device)
        next_obs = torch.as_tensor(batch["next_obs"], device=self.device)
        terminated = torch.as_tensor(batch["terminated"], device=self.device)

        q = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if c.double_dqn:
                next_a = self.q_net(next_obs).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_obs).gather(1, next_a).squeeze(1)
            else:
                next_q = self.target_net(next_obs).max(dim=1).values
            target = rewards + c.gamma * (1.0 - terminated) * next_q

        loss = F.smooth_l1_loss(q, target) if c.loss == "huber" else F.mse_loss(q, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if c.max_grad_norm:
            nn.utils.clip_grad_norm_(self._trainable_parameters(), c.max_grad_norm)
        self.optimizer.step()
        self.grad_updates += 1
        return float(loss.item())

    @torch.no_grad()
    def update_target(self) -> None:
        tau = self.config.tau
        if tau >= 1.0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        else:
            for p_t, p in zip(self.target_net.parameters(), self.q_net.parameters()):
                p_t.mul_(1.0 - tau).add_(p, alpha=tau)

    def sync_target(self) -> None:
        """Hard-copy the online network into the target network."""
        self.target_net.load_state_dict(self.q_net.state_dict())

    # ------------------------------------------------------------------ freezing / optimiser
    def _trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.q_net.parameters() if p.requires_grad]

    def rebuild_optimizer(self, lr: float | None = None) -> None:
        """Fresh Adam over the currently trainable parameters (optimiser state is never transferred)."""
        self.optimizer = torch.optim.Adam(self._trainable_parameters(), lr=lr or self.config.lr)

    def freeze_layers(self, layer_names: Iterable[str]) -> None:
        for name in layer_names:
            for p in self.q_net.get_layer(name).parameters():
                p.requires_grad_(False)
            self.frozen_layers.add(name)
        self.rebuild_optimizer()

    def unfreeze_all(self) -> None:
        for p in self.q_net.parameters():
            p.requires_grad_(True)
        self.frozen_layers.clear()
        self.rebuild_optimizer()

    def reset_progress(self) -> None:
        """Restart the step counters (epsilon schedule, warm-up, target updates)."""
        self.env_steps = 0
        self.grad_updates = 0

    # ------------------------------------------------------------------ checkpoints
    def checkpoint(self, include_buffer: bool = False, extra: dict | None = None) -> dict:
        ckpt = {
            "q_net": {k: v.detach().cpu().clone() for k, v in self.q_net.state_dict().items()},
            "architecture": self.q_net.architecture(),
            "config": self.config.to_dict(),
            "seed": self.seed,
            "env_steps": self.env_steps,
            "extra": extra or {},
        }
        if include_buffer:
            ckpt["buffer"] = self.buffer.state_dict()
        return ckpt

    def save(self, path: str | Path, include_buffer: bool = False, extra: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(self.checkpoint(include_buffer, extra), tmp)
        tmp.replace(path)
        return path

    @staticmethod
    def load_checkpoint(path: str | Path) -> dict:
        # weights_only=False: our own checkpoints also hold config dicts and NumPy replay data.
        return torch.load(Path(path), map_location="cpu", weights_only=False)

    @classmethod
    def from_checkpoint(cls, ckpt: dict | str | Path, config: DQNConfig | None = None,
                        seed: int | None = None, load_buffer: bool = False) -> "DQNAgent":
        if not isinstance(ckpt, dict):
            ckpt = cls.load_checkpoint(ckpt)
        arch = ckpt["architecture"]
        config = config or DQNConfig.from_dict(ckpt["config"])
        agent = cls(arch["obs_dim"], arch["n_actions"], config, seed if seed is not None else ckpt["seed"])
        agent.q_net.load_state_dict(ckpt["q_net"])
        agent.sync_target()
        if load_buffer and "buffer" in ckpt:
            agent.buffer.load_state_dict(ckpt["buffer"])
        return agent
