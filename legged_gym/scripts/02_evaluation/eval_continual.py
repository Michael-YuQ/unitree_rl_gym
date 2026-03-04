#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import isaacgym  # noqa: F401
from isaacgym import gymutil
import numpy as np
import torch

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.continual import (
    ContinualOnPolicyRunner,
    apply_stage_to_cfg,
    compute_cl_metrics,
    default_go2_stages,
    save_matrix_csv,
)
from legged_gym.utils import class_to_dict, task_registry


def get_args():
    custom_parameters = [
        {"name": "--run_dir", "type": str, "default": ""},
        {"name": "--task", "type": str, "default": "go2"},
        {"name": "--headless", "action": "store_true", "default": True},
        {"name": "--rl_device", "type": str, "default": "cuda:0"},
        {"name": "--num_envs_eval", "type": int, "default": 1024},
        {"name": "--num_eval_episodes", "type": int, "default": 200},
        {"name": "--seed", "type": int, "default": 42},
    ]
    args = gymutil.parse_arguments(description="Continual Evaluation", custom_parameters=custom_parameters)

    args.sim_device_id = args.compute_device_id
    args.sim_device = args.sim_device_type
    if args.sim_device == "cuda":
        args.sim_device += f":{args.sim_device_id}"

    # Keep compatibility with legged_gym helper signature.
    args.num_envs = args.num_envs_eval

    if not args.run_dir:
        raise ValueError("--run_dir is required")
    return args


def _safe_mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def evaluate_checkpoint_on_stage(args, checkpoint_path: str, eval_stage, max_episodes: int) -> Dict[str, float]:
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.seed = args.seed
    env_cfg.env.num_envs = args.num_envs_eval
    env_cfg = apply_stage_to_cfg(env_cfg, eval_stage)

    # More deterministic evaluation settings.
    env_cfg.domain_rand.push_robots = env_cfg.domain_rand.push_robots
    env_cfg.commands.curriculum = False

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner = ContinualOnPolicyRunner(
        env=env,
        train_cfg=class_to_dict(train_cfg),
        log_dir=None,
        device=args.rl_device,
    )
    runner.load(checkpoint_path, load_optimizer=False)
    policy = runner.get_inference_policy(device=args.rl_device)

    obs = env.get_observations().to(args.rl_device)
    num_envs = env.num_envs

    ep_rew = torch.zeros(num_envs, device=args.rl_device)
    ep_len = torch.zeros(num_envs, device=args.rl_device)
    ep_energy = torch.zeros(num_envs, device=args.rl_device)
    ep_track = torch.zeros(num_envs, device=args.rl_device)

    rewards: List[float] = []
    lengths: List[float] = []
    energies: List[float] = []
    tracks: List[float] = []
    success = 0
    falls = 0

    # Hard cap to avoid infinite loops in unstable policies.
    max_steps = int(max_episodes * env.max_episode_length * 2)
    steps = 0

    while len(rewards) < max_episodes and steps < max_steps:
        with torch.no_grad():
            actions = policy(obs)

        obs, _, rew, dones, infos = env.step(actions)
        obs = obs.to(args.rl_device)
        rew = rew.to(args.rl_device)
        dones = dones.to(args.rl_device)

        ep_rew += rew
        ep_len += 1

        # Engineering metrics
        inst_energy = torch.sum(torch.abs(env.torques * env.dof_vel), dim=1)
        cmd_err = torch.sqrt(
            torch.sum((env.commands[:, :2] - env.base_lin_vel[:, :2]).pow(2), dim=1)
            + (env.commands[:, 2] - env.base_ang_vel[:, 2]).pow(2)
        )
        ep_energy += inst_energy
        ep_track += cmd_err

        done_idx = (dones > 0).nonzero(as_tuple=False)
        if done_idx.ndim == 2 and done_idx.shape[1] > 1:
            done_ids = done_idx[:, 0]
        else:
            done_ids = done_idx.flatten()
        time_outs = infos.get("time_outs", torch.zeros(num_envs, dtype=torch.bool, device=args.rl_device))

        for idx in done_ids.tolist():
            rewards.append(ep_rew[idx].item())
            lengths.append(ep_len[idx].item())
            energies.append((ep_energy[idx] / ep_len[idx].clamp(min=1.0)).item())
            tracks.append((ep_track[idx] / ep_len[idx].clamp(min=1.0)).item())

            if bool(time_outs[idx].item()):
                success += 1
            else:
                falls += 1

            ep_rew[idx] = 0
            ep_len[idx] = 0
            ep_energy[idx] = 0
            ep_track[idx] = 0

            if len(rewards) >= max_episodes:
                break

        steps += 1

    result = {
        "mean_reward": _safe_mean(rewards),
        "mean_episode_length": _safe_mean(lengths),
        "success_rate": (success / len(rewards)) if rewards else 0.0,
        "fall_rate": (falls / len(rewards)) if rewards else 0.0,
        "tracking_error": _safe_mean(tracks),
        "energy": _safe_mean(energies),
        "episodes": len(rewards),
    }

    runner.close()
    del runner
    del env
    torch.cuda.empty_cache()

    return result


def main():
    args = get_args()
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    stage_meta_path = run_dir / "stages.json"
    if not stage_meta_path.exists():
        raise FileNotFoundError(f"Missing {stage_meta_path}")

    with stage_meta_path.open("r", encoding="utf-8") as f:
        stage_records = json.load(f)

    stages = default_go2_stages()
    stage_names = [f"S{s.index}_{s.name}" for s in stages]
    n = len(stages)

    reward_m = np.zeros((n, n), dtype=np.float32)
    success_m = np.zeros((n, n), dtype=np.float32)
    fall_m = np.zeros((n, n), dtype=np.float32)
    track_m = np.zeros((n, n), dtype=np.float32)
    energy_m = np.zeros((n, n), dtype=np.float32)

    detailed = {}

    for rec in stage_records:
        i = int(rec["stage_index"]) - 1
        ckpt = rec["checkpoint"]
        after_stage = stages[i]

        print("=" * 80)
        print(f"Evaluating checkpoint after stage {after_stage.index}: {ckpt}")
        print("=" * 80)

        detailed_key = f"after_{after_stage.index}_{after_stage.name}"
        detailed[detailed_key] = {}

        for j, eval_stage in enumerate(stages):
            stats = evaluate_checkpoint_on_stage(
                args=args,
                checkpoint_path=ckpt,
                eval_stage=eval_stage,
                max_episodes=args.num_eval_episodes,
            )
            reward_m[i, j] = stats["mean_reward"]
            success_m[i, j] = stats["success_rate"]
            fall_m[i, j] = stats["fall_rate"]
            track_m[i, j] = stats["tracking_error"]
            energy_m[i, j] = stats["energy"]
            detailed[detailed_key][f"eval_{eval_stage.index}_{eval_stage.name}"] = stats

            print(
                f"after S{after_stage.index} -> eval S{eval_stage.index}: "
                f"reward={stats['mean_reward']:.3f}, SR={stats['success_rate']:.3f}, "
                f"fall={stats['fall_rate']:.3f}, track={stats['tracking_error']:.3f}, energy={stats['energy']:.3f}"
            )

    cl_metrics = compute_cl_metrics(reward_m)

    out_dir = run_dir / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    save_matrix_csv(str(out_dir / "reward_matrix.csv"), reward_m, stage_names, stage_names)
    save_matrix_csv(str(out_dir / "success_matrix.csv"), success_m, stage_names, stage_names)
    save_matrix_csv(str(out_dir / "fall_matrix.csv"), fall_m, stage_names, stage_names)
    save_matrix_csv(str(out_dir / "tracking_matrix.csv"), track_m, stage_names, stage_names)
    save_matrix_csv(str(out_dir / "energy_matrix.csv"), energy_m, stage_names, stage_names)

    report = {
        "run_dir": str(run_dir),
        "metrics": cl_metrics,
        "stage_names": stage_names,
        "detailed": detailed,
    }
    with (out_dir / "continual_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Continual evaluation complete")
    print(f"AA  : {cl_metrics['AA']:.6f}")
    print(f"BWT : {cl_metrics['BWT']:.6f}")
    print(f"FM  : {cl_metrics['FM']:.6f}")
    print(f"Output: {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
