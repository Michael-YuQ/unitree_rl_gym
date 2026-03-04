#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List

import isaacgym  # noqa: F401
from isaacgym import gymapi, gymutil
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.continual import (
    ContinualOnPolicyRunner,
    EWCRegularizer,
    ReplayBuffer,
    apply_stage_to_cfg,
    default_go2_stages,
)
from legged_gym.utils import class_to_dict, task_registry


def parse_stage_iterations(raw: str, num_stages: int) -> List[int]:
    values = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if len(values) == 1:
        values = values * num_stages
    if len(values) != num_stages:
        raise ValueError(f"stage_iterations expects 1 or {num_stages} values, got {values}")
    return values


def get_args():
    custom_parameters = [
        {"name": "--task", "type": str, "default": "go2"},
        {"name": "--headless", "action": "store_true", "default": True},
        {"name": "--rl_device", "type": str, "default": "cuda:0"},
        {"name": "--num_envs", "type": int, "default": 4096},
        {"name": "--seed", "type": int, "default": 42},
        {"name": "--method", "type": str, "default": "hybrid"},
        {"name": "--experiment_name", "type": str, "default": "go2_continual"},
        {"name": "--run_name", "type": str, "default": ""},
        {"name": "--stage_iterations", "type": str, "default": "1000"},
        {"name": "--save_interval", "type": int, "default": 50},
        {"name": "--log_root", "type": str, "default": ""},
        {"name": "--ewc_lambda", "type": float, "default": 50.0},
        {"name": "--ewc_gamma", "type": float, "default": 1.0},
        {"name": "--fisher_batch_size", "type": int, "default": 2048},
        {"name": "--fisher_max_samples", "type": int, "default": 50000},
        {"name": "--replay_capacity", "type": int, "default": 200000},
        {"name": "--replay_collect_steps", "type": int, "default": 64},
        {"name": "--replay_coef", "type": float, "default": 0.1},
        {"name": "--replay_batch_size", "type": int, "default": 8192},
    ]
    args = gymutil.parse_arguments(description="Continual Learning Trainer", custom_parameters=custom_parameters)

    args.sim_device_id = args.compute_device_id
    args.sim_device = args.sim_device_type
    if args.sim_device == "cuda":
        args.sim_device += f":{args.sim_device_id}"

    args.method = args.method.lower()
    valid_methods = {"sft", "ewc", "er", "hybrid"}
    if args.method not in valid_methods:
        raise ValueError(f"Unsupported method '{args.method}', choose from {sorted(valid_methods)}")
    return args


def build_run_dir(args) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name.strip() or f"{args.method}_seed{args.seed}"
    root = Path(args.log_root) if args.log_root else Path(LEGGED_GYM_ROOT_DIR) / "logs" / "continual"
    run_dir = root / args.experiment_name / f"{timestamp}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_run_meta(run_dir: Path, args, stages, stage_iters):
    def _jsonable(value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [_jsonable(v) for v in value]
        if isinstance(value, dict):
            return {str(k): _jsonable(v) for k, v in value.items()}
        return str(value)

    payload = {
        "created_at": datetime.now().isoformat(),
        "args": {k: _jsonable(v) for k, v in vars(args).items()},
        "stages": [
            {
                "index": s.index,
                "name": s.name,
                "description": s.description,
                "iterations": stage_iters[i],
            }
            for i, s in enumerate(stages)
        ],
    }
    with (run_dir / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_stage(
    args,
    stage,
    stage_iters,
    run_dir,
    prev_ckpt,
    ewc_regularizer,
    replay_buffer,
):
    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.seed = args.seed
    env_cfg.env.num_envs = args.num_envs
    env_cfg = apply_stage_to_cfg(env_cfg, stage)

    train_cfg.seed = args.seed
    train_cfg.runner.max_iterations = stage_iters
    train_cfg.runner.save_interval = args.save_interval
    train_cfg.runner.experiment_name = args.experiment_name
    train_cfg.runner.run_name = f"{args.method}_stage{stage.index}_{stage.name}"

    stage_dir = run_dir / f"stage{stage.index}_{stage.name}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)
    runner = ContinualOnPolicyRunner(
        env=env,
        train_cfg=class_to_dict(train_cfg),
        log_dir=str(stage_dir),
        device=args.rl_device,
        ewc_regularizer=ewc_regularizer,
        replay_buffer=replay_buffer,
        replay_coef=(args.replay_coef if args.method in {"er", "hybrid"} else 0.0),
        replay_batch_size=args.replay_batch_size,
    )

    if prev_ckpt is not None:
        print(f"[Stage {stage.index}] Loading checkpoint: {prev_ckpt}")
        runner.load(prev_ckpt, load_optimizer=False)

    print("=" * 80)
    print(f"Stage {stage.index}/{4}: {stage.name}")
    print(stage.description)
    print(f"Method: {args.method}")
    print(f"Iterations: {stage_iters}")
    print(f"Num envs: {args.num_envs}")
    print(f"Device: {args.rl_device}")
    print("=" * 80)

    runner.learn(num_learning_iterations=stage_iters, init_at_random_ep_len=True)

    final_ckpt = stage_dir / f"model_stage{stage.index}_final.pt"
    runner.save(str(final_ckpt), infos={"stage": stage.name, "method": args.method})

    obs_samples, action_samples = runner.collect_replay_samples(num_steps=args.replay_collect_steps)

    if ewc_regularizer is not None:
        ewc_regularizer.add_task(
            actor_critic=runner.alg.actor_critic,
            observations=obs_samples,
            actions=action_samples,
            fisher_batch_size=args.fisher_batch_size,
            fisher_max_samples=args.fisher_max_samples,
        )

    # Stage summary
    with (stage_dir / "stage_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "stage": stage.name,
                "stage_index": stage.index,
                "final_checkpoint": str(final_ckpt),
                "obs_samples": int(obs_samples.shape[0]),
                "replay_size": int(replay_buffer.size) if replay_buffer is not None else 0,
                "ewc_tasks": int(ewc_regularizer.num_tasks()) if ewc_regularizer is not None else 0,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    runner.close()
    del runner
    del env
    torch.cuda.empty_cache()

    return str(final_ckpt), obs_samples, action_samples


def main():
    args = get_args()

    stages = default_go2_stages()
    stage_iters = parse_stage_iterations(args.stage_iterations, len(stages))

    run_dir = build_run_dir(args)
    save_run_meta(run_dir, args, stages, stage_iters)

    ewc_regularizer = None
    replay_buffer = None

    if args.method in {"ewc", "hybrid"}:
        ewc_regularizer = EWCRegularizer(
            lambda_ewc=args.ewc_lambda,
            gamma=args.ewc_gamma,
            device=args.rl_device,
        )
    if args.method in {"er", "hybrid"}:
        replay_buffer = ReplayBuffer(capacity=args.replay_capacity, seed=args.seed)

    print(f"Run dir: {run_dir}")
    print(f"Method: {args.method}")
    print(f"Stages: {[s.name for s in stages]}")
    print(f"Stage iterations: {stage_iters}")

    previous_ckpt = None
    all_stage_records = []

    for idx, stage in enumerate(stages):
        ckpt, obs_samples, action_samples = run_stage(
            args=args,
            stage=stage,
            stage_iters=stage_iters[idx],
            run_dir=run_dir,
            prev_ckpt=previous_ckpt,
            ewc_regularizer=ewc_regularizer,
            replay_buffer=replay_buffer,
        )

        if replay_buffer is not None:
            replay_buffer.add_batch(obs_samples, action_samples)

        previous_ckpt = ckpt
        all_stage_records.append(
            {
                "stage_index": stage.index,
                "stage_name": stage.name,
                "checkpoint": ckpt,
                "replay_size": int(replay_buffer.size) if replay_buffer is not None else 0,
                "ewc_tasks": int(ewc_regularizer.num_tasks()) if ewc_regularizer is not None else 0,
            }
        )

    with (run_dir / "stages.json").open("w", encoding="utf-8") as f:
        json.dump(all_stage_records, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("Continual training finished")
    print(f"Run dir: {run_dir}")
    print(f"Final checkpoint: {previous_ckpt}")
    print("=" * 80)


if __name__ == "__main__":
    main()
