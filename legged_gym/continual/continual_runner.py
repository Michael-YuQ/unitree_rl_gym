from __future__ import annotations

import os
import statistics
import time
from collections import deque
from typing import Optional, Tuple

import torch
from torch.utils.tensorboard import SummaryWriter

from rsl_rl.modules import ActorCritic, ActorCriticRecurrent

from .continual_ppo import ContinualPPO


class ContinualOnPolicyRunner:
    """Minimal runner compatible with unitree_rl_gym's rsl_rl 1.x stack."""

    def __init__(
        self,
        env,
        train_cfg: dict,
        log_dir: Optional[str] = None,
        device: str = "cpu",
        ewc_regularizer=None,
        replay_buffer=None,
        replay_coef: float = 0.0,
        replay_batch_size: int = 8192,
    ):
        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]

        self.device = device
        self.env = env
        self.log_dir = log_dir

        if self.env.num_privileged_obs is not None:
            num_critic_obs = self.env.num_privileged_obs
        else:
            num_critic_obs = self.env.num_obs

        actor_critic_class = eval(self.cfg["policy_class_name"])
        actor_critic = actor_critic_class(
            self.env.num_obs,
            num_critic_obs,
            self.env.num_actions,
            **self.policy_cfg,
        ).to(self.device)

        self.alg = ContinualPPO(
            actor_critic,
            device=self.device,
            ewc_regularizer=ewc_regularizer,
            replay_buffer=replay_buffer,
            replay_coef=replay_coef,
            replay_batch_size=replay_batch_size,
            **self.alg_cfg,
        )

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [self.env.num_obs],
            [self.env.num_privileged_obs],
            [self.env.num_actions],
        )

        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0.0
        self.current_learning_iteration = 0

        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)

        _, _ = self.env.reset()

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations()
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        self.alg.actor_critic.train()

        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    obs, privileged_obs, rewards, dones, infos = self.env.step(actions)
                    critic_obs = privileged_obs if privileged_obs is not None else obs
                    obs = obs.to(self.device)
                    critic_obs = critic_obs.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    self.alg.process_env_step(rewards, dones, infos)

                    if self.log_dir is not None:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                        lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

                stop = time.time()
                collection_time = stop - start
                start = stop
                self.alg.compute_returns(critic_obs)

            mean_value_loss, mean_surrogate_loss, mean_ewc_loss, mean_replay_loss = self.alg.update()
            stop = time.time()
            learn_time = stop - start

            if self.log_dir is not None:
                self.log(
                    it=it,
                    num_learning_iterations=num_learning_iterations,
                    collection_time=collection_time,
                    learn_time=learn_time,
                    mean_value_loss=mean_value_loss,
                    mean_surrogate_loss=mean_surrogate_loss,
                    mean_ewc_loss=mean_ewc_loss,
                    mean_replay_loss=mean_replay_loss,
                    rewbuffer=rewbuffer,
                    lenbuffer=lenbuffer,
                    ep_infos=ep_infos,
                )

            if self.log_dir is not None and it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))

            ep_infos.clear()

        self.current_learning_iteration += num_learning_iterations
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def log(self, it, num_learning_iterations, collection_time, learn_time, mean_value_loss, mean_surrogate_loss, mean_ewc_loss, mean_replay_loss, rewbuffer, lenbuffer, ep_infos, width=100, pad=38):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += collection_time + learn_time
        iteration_time = collection_time + learn_time

        ep_string = ""
        if ep_infos:
            for key in ep_infos[0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in ep_infos:
                    value = ep_info[key]
                    if not isinstance(value, torch.Tensor):
                        value = torch.tensor([value])
                    if len(value.shape) == 0:
                        value = value.unsqueeze(0)
                    infotensor = torch.cat((infotensor, value.to(self.device)))
                val = torch.mean(infotensor)
                self.writer.add_scalar("Episode/" + key, val, it)
                ep_string += f"{('Mean episode ' + key + ':'):>{pad}} {val:.4f}\n"

        mean_std = self.alg.actor_critic.std.mean()
        fps = int(self.num_steps_per_env * self.env.num_envs / (collection_time + learn_time))

        self.writer.add_scalar("Loss/value_function", mean_value_loss, it)
        self.writer.add_scalar("Loss/surrogate", mean_surrogate_loss, it)
        self.writer.add_scalar("Loss/ewc", mean_ewc_loss, it)
        self.writer.add_scalar("Loss/replay", mean_replay_loss, it)
        self.writer.add_scalar("Loss/learning_rate", self.alg.learning_rate, it)
        self.writer.add_scalar("Policy/mean_noise_std", mean_std.item(), it)
        self.writer.add_scalar("Perf/total_fps", fps, it)
        self.writer.add_scalar("Perf/collection_time", collection_time, it)
        self.writer.add_scalar("Perf/learning_time", learn_time, it)

        if len(rewbuffer) > 0:
            self.writer.add_scalar("Train/mean_reward", statistics.mean(rewbuffer), it)
            self.writer.add_scalar("Train/mean_episode_length", statistics.mean(lenbuffer), it)
            self.writer.add_scalar("Train/mean_reward/time", statistics.mean(rewbuffer), self.tot_time)
            self.writer.add_scalar("Train/mean_episode_length/time", statistics.mean(lenbuffer), self.tot_time)

        title = f" Learning iteration {it}/{self.current_learning_iteration + num_learning_iterations} "
        if len(rewbuffer) > 0:
            log_string = (
                f"{'#' * width}\n"
                f"{title.center(width, ' ')}\n\n"
                f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {collection_time:.3f}s, learning: {learn_time:.3f}s)\n"
                f"{'Value function loss:':>{pad}} {mean_value_loss:.4f}\n"
                f"{'Surrogate loss:':>{pad}} {mean_surrogate_loss:.4f}\n"
                f"{'EWC loss:':>{pad}} {mean_ewc_loss:.6f}\n"
                f"{'Replay loss:':>{pad}} {mean_replay_loss:.6f}\n"
                f"{'Mean action noise std:':>{pad}} {mean_std.item():.3f}\n"
                f"{'Mean reward:':>{pad}} {statistics.mean(rewbuffer):.3f}\n"
                f"{'Mean episode length:':>{pad}} {statistics.mean(lenbuffer):.3f}\n"
            )
        else:
            log_string = (
                f"{'#' * width}\n"
                f"{title.center(width, ' ')}\n\n"
                f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {collection_time:.3f}s, learning: {learn_time:.3f}s)\n"
                f"{'Value function loss:':>{pad}} {mean_value_loss:.4f}\n"
                f"{'Surrogate loss:':>{pad}} {mean_surrogate_loss:.4f}\n"
                f"{'EWC loss:':>{pad}} {mean_ewc_loss:.6f}\n"
                f"{'Replay loss:':>{pad}} {mean_replay_loss:.6f}\n"
                f"{'Mean action noise std:':>{pad}} {mean_std.item():.3f}\n"
            )

        log_string += ep_string
        log_string += (
            f"{'-' * width}\n"
            f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
            f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
            f"{'Total time:':>{pad}} {self.tot_time:.2f}s\n"
            f"{'ETA:':>{pad}} {self.tot_time / (it + 1) * (num_learning_iterations - it):.1f}s\n"
        )
        print(log_string)

    def save(self, path: str, infos: dict = None):
        torch.save(
            {
                "model_state_dict": self.alg.actor_critic.state_dict(),
                "optimizer_state_dict": self.alg.optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
            },
            path,
        )

    def load(self, path: str, load_optimizer: bool = True):
        loaded = torch.load(path, map_location=self.device)
        self.alg.actor_critic.load_state_dict(loaded["model_state_dict"])
        if load_optimizer and "optimizer_state_dict" in loaded:
            self.alg.optimizer.load_state_dict(loaded["optimizer_state_dict"])
        self.current_learning_iteration = loaded.get("iter", 0)
        return loaded.get("infos", None)

    def get_inference_policy(self, device: Optional[str] = None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference

    @torch.no_grad()
    def collect_replay_samples(self, num_steps: int = 64) -> Tuple[torch.Tensor, torch.Tensor]:
        """Collects observation-action pairs using current policy."""
        self.alg.actor_critic.eval()
        obs = self.env.get_observations().to(self.device)
        obs_all = []
        act_all = []

        for _ in range(num_steps):
            actions = self.alg.actor_critic.act(obs).detach()
            obs_all.append(obs.detach().cpu())
            act_all.append(actions.detach().cpu())
            obs, _, _, _, _ = self.env.step(actions)
            obs = obs.to(self.device)

        obs_cat = torch.cat(obs_all, dim=0)
        act_cat = torch.cat(act_all, dim=0)
        return obs_cat, act_cat

    def close(self):
        if hasattr(self.env, "viewer") and self.env.viewer is not None:
            self.env.gym.destroy_viewer(self.env.viewer)
            self.env.viewer = None
        if hasattr(self.env, "sim") and self.env.sim is not None:
            self.env.gym.destroy_sim(self.env.sim)
            self.env.sim = None
