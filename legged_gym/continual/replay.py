from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class ReplayBatch:
    observations: torch.Tensor
    actions: torch.Tensor


class ReplayBuffer:
    """Simple FIFO replay storage for old-stage observation/action pairs."""

    def __init__(self, capacity: int = 200_000, seed: int = 1):
        self.capacity = int(capacity)
        self.obs: Optional[torch.Tensor] = None
        self.actions: Optional[torch.Tensor] = None
        self._size = 0
        self._ptr = 0
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)

    @property
    def size(self) -> int:
        return self._size

    def add_batch(self, observations: torch.Tensor, actions: torch.Tensor):
        """Adds flattened [N, D] observations/actions to the replay buffer on CPU."""
        obs = observations.detach().to("cpu", non_blocking=False)
        act = actions.detach().to("cpu", non_blocking=False)

        if obs.ndim > 2:
            obs = obs.reshape(-1, obs.shape[-1])
        if act.ndim > 2:
            act = act.reshape(-1, act.shape[-1])

        if obs.shape[0] != act.shape[0]:
            raise ValueError(f"obs/actions size mismatch: {obs.shape} vs {act.shape}")

        if self.obs is None:
            self.obs = torch.zeros((self.capacity, obs.shape[-1]), dtype=obs.dtype)
            self.actions = torch.zeros((self.capacity, act.shape[-1]), dtype=act.dtype)

        n = obs.shape[0]
        if n >= self.capacity:
            # Keep the newest chunk only.
            self.obs.copy_(obs[-self.capacity :])
            self.actions.copy_(act[-self.capacity :])
            self._size = self.capacity
            self._ptr = 0
            return

        end = self._ptr + n
        if end <= self.capacity:
            self.obs[self._ptr : end].copy_(obs)
            self.actions[self._ptr : end].copy_(act)
        else:
            first = self.capacity - self._ptr
            second = n - first
            self.obs[self._ptr :].copy_(obs[:first])
            self.actions[self._ptr :].copy_(act[:first])
            self.obs[:second].copy_(obs[first:])
            self.actions[:second].copy_(act[first:])

        self._ptr = (self._ptr + n) % self.capacity
        self._size = min(self.capacity, self._size + n)

    def sample(self, batch_size: int, device: str) -> ReplayBatch:
        if self._size == 0 or self.obs is None or self.actions is None:
            raise RuntimeError("ReplayBuffer is empty")

        bs = min(int(batch_size), self._size)
        idx = torch.randint(0, self._size, (bs,), generator=self.generator)
        obs = self.obs[idx].to(device, non_blocking=True)
        act = self.actions[idx].to(device, non_blocking=True)
        return ReplayBatch(observations=obs, actions=act)
