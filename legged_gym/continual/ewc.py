from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch


@dataclass
class EWCTaskData:
    params_star: Dict[str, torch.Tensor]
    fisher_diag: Dict[str, torch.Tensor]


class EWCRegularizer:
    """Diagonal-Fisher EWC regularizer across sequential stages."""

    def __init__(self, lambda_ewc: float = 50.0, gamma: float = 1.0, device: str = "cuda:0"):
        self.lambda_ewc = float(lambda_ewc)
        self.gamma = float(gamma)
        self.device = device
        self.tasks: List[EWCTaskData] = []

    def num_tasks(self) -> int:
        return len(self.tasks)

    @torch.no_grad()
    def _snapshot_params(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        return {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}

    def estimate_fisher(
        self,
        actor_critic: torch.nn.Module,
        observations: torch.Tensor,
        actions: torch.Tensor,
        batch_size: int = 2048,
        max_samples: int = 50_000,
    ) -> Dict[str, torch.Tensor]:
        actor_critic.eval()

        obs = observations.detach()
        act = actions.detach()
        if obs.ndim > 2:
            obs = obs.reshape(-1, obs.shape[-1])
        if act.ndim > 2:
            act = act.reshape(-1, act.shape[-1])

        total = obs.shape[0]
        if total == 0:
            raise ValueError("Cannot estimate fisher from empty observations")

        if total > max_samples:
            idx = torch.randperm(total, device=obs.device)[:max_samples]
            obs = obs[idx]
            act = act[idx]
            total = max_samples

        obs = obs.to(self.device)
        act = act.to(self.device)

        fisher = {name: torch.zeros_like(p, device=self.device) for name, p in actor_critic.named_parameters() if p.requires_grad}
        seen = 0

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            obs_b = obs[start:end]
            act_b = act[start:end]
            bs = obs_b.shape[0]

            actor_critic.zero_grad(set_to_none=True)
            actor_critic.act(obs_b)
            log_prob = actor_critic.get_actions_log_prob(act_b)
            nll = -log_prob.mean()
            nll.backward()

            scale = float(bs) / float(total)
            for name, p in actor_critic.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[name] += scale * p.grad.detach().pow(2)
            seen += bs

        if seen == 0:
            raise RuntimeError("Fisher estimation failed: no samples were processed")
        return fisher

    def add_task(
        self,
        actor_critic: torch.nn.Module,
        observations: torch.Tensor,
        actions: torch.Tensor,
        fisher_batch_size: int = 2048,
        fisher_max_samples: int = 50_000,
    ):
        # Apply exponential decay over previous Fisher terms when gamma < 1.
        if self.gamma < 1.0:
            for task in self.tasks:
                for name in task.fisher_diag:
                    task.fisher_diag[name].mul_(self.gamma)

        fisher = self.estimate_fisher(
            actor_critic,
            observations,
            actions,
            batch_size=fisher_batch_size,
            max_samples=fisher_max_samples,
        )
        params_star = self._snapshot_params(actor_critic)
        self.tasks.append(EWCTaskData(params_star=params_star, fisher_diag=fisher))

    def penalty(self, actor_critic: torch.nn.Module) -> torch.Tensor:
        if not self.tasks:
            return torch.zeros((), device=self.device)

        loss = torch.zeros((), device=self.device)
        for task in self.tasks:
            for name, param in actor_critic.named_parameters():
                if not param.requires_grad:
                    continue
                star = task.params_star[name]
                fisher = task.fisher_diag[name]
                loss = loss + (fisher * (param - star).pow(2)).sum()

        return 0.5 * self.lambda_ewc * loss
