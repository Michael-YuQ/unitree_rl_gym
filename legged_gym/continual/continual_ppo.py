from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO


class ContinualPPO(PPO):
    """PPO with optional EWC regularization and replay distillation loss."""

    def __init__(
        self,
        *args,
        ewc_regularizer=None,
        replay_buffer=None,
        replay_coef: float = 0.0,
        replay_batch_size: int = 8192,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ewc_regularizer = ewc_regularizer
        self.replay_buffer = replay_buffer
        self.replay_coef = float(replay_coef)
        self.replay_batch_size = int(replay_batch_size)

    def update(self):
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_ewc_loss = 0.0
        mean_replay_loss = 0.0

        if self.actor_critic.is_recurrent:
            generator = self.storage.reccurent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for (
            obs_batch,
            critic_obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:
            self.actor_critic.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            ewc_loss = torch.zeros((), device=self.device)
            if self.ewc_regularizer is not None and self.ewc_regularizer.num_tasks() > 0:
                ewc_loss = self.ewc_regularizer.penalty(self.actor_critic)

            replay_loss = torch.zeros((), device=self.device)
            if self.replay_buffer is not None and self.replay_coef > 0.0 and self.replay_buffer.size > 0:
                replay_batch = self.replay_buffer.sample(self.replay_batch_size, self.device)
                self.actor_critic.act(replay_batch.observations)
                replay_mu = self.actor_critic.action_mean
                replay_loss = (replay_mu - replay_batch.actions).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + ewc_loss
                + self.replay_coef * replay_loss
            )

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_ewc_loss += ewc_loss.item()
            mean_replay_loss += replay_loss.item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_ewc_loss /= num_updates
        mean_replay_loss /= num_updates
        self.storage.clear()

        return mean_value_loss, mean_surrogate_loss, mean_ewc_loss, mean_replay_loss
