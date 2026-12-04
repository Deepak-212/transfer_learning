"""Uniform experience replay buffer backed by pre-allocated NumPy arrays."""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Circular buffer of (obs, action, reward, next_obs, terminated) transitions.

    ``terminated`` is stored separately from time-limit truncation: the DQN target
    bootstraps through truncated steps (the pole was still up when time ran out) and
    stops bootstrapping only on true termination.
    """

    def __init__(self, capacity: int, obs_dim: int, seed: int | None = None):
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(self, obs, action: int, reward: float, next_obs, terminated: bool) -> None:
        i = self.ptr
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.terminated[i] = float(terminated)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty replay buffer")
        idx = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": self.obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self.next_obs[idx],
            "terminated": self.terminated[idx],
        }

    def clear(self) -> None:
        self.ptr = 0
        self.size = 0

    # ------------------------------------------------------------------ (de)serialisation
    def _chronological(self, arr: np.ndarray) -> np.ndarray:
        """Stored transitions ordered oldest -> newest."""
        if self.size < self.capacity:
            return arr[: self.size].copy()
        return np.roll(arr, -self.ptr, axis=0).copy()

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            "obs": self._chronological(self.obs),
            "actions": self._chronological(self.actions),
            "rewards": self._chronological(self.rewards),
            "next_obs": self._chronological(self.next_obs),
            "terminated": self._chronological(self.terminated),
        }

    def load_state_dict(self, state: dict) -> None:
        """Load transitions (keeps the most recent ``capacity`` if there are more)."""
        n = len(state["actions"])
        keep = min(n, self.capacity)
        start = n - keep
        self.clear()
        for key, arr in (("obs", self.obs), ("actions", self.actions), ("rewards", self.rewards),
                         ("next_obs", self.next_obs), ("terminated", self.terminated)):
            arr[:keep] = np.asarray(state[key])[start:]
        self.size = keep
        self.ptr = keep % self.capacity
