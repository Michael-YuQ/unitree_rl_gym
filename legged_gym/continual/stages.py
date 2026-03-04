from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class StageSpec:
    index: int
    name: str
    description: str


def default_go2_stages() -> List[StageSpec]:
    return [
        StageSpec(1, "flat_ground", "Flat terrain, fixed friction, no dynamics randomization."),
        StageSpec(2, "dynamic_physics", "Flat terrain with mass/friction/noise/push perturbations."),
        StageSpec(3, "rough_terrain", "Trimesh rough terrain with random slopes and bumps."),
        StageSpec(4, "discrete_steps", "Stairs and stepping-stones focused terrain mix."),
    ]


def apply_stage_to_cfg(env_cfg, stage: StageSpec):
    """Mutates env_cfg in-place based on continual learning stage."""
    # Shared defaults across stages
    env_cfg.env.episode_length_s = 20
    env_cfg.commands.curriculum = False
    env_cfg.terrain.curriculum = False

    if stage.name == "flat_ground":
        env_cfg.terrain.mesh_type = "plane"
        env_cfg.terrain.measure_heights = False
        env_cfg.terrain.static_friction = 1.0
        env_cfg.terrain.dynamic_friction = 1.0

        env_cfg.domain_rand.randomize_friction = False
        env_cfg.domain_rand.friction_range = [1.0, 1.0]
        env_cfg.domain_rand.randomize_base_mass = False
        env_cfg.domain_rand.added_mass_range = [0.0, 0.0]
        env_cfg.domain_rand.push_robots = False
        env_cfg.domain_rand.max_push_vel_xy = 0.0

        env_cfg.noise.add_noise = True
        env_cfg.noise.noise_level = 0.5

    elif stage.name == "dynamic_physics":
        env_cfg.terrain.mesh_type = "plane"
        env_cfg.terrain.measure_heights = False

        env_cfg.domain_rand.randomize_friction = True
        env_cfg.domain_rand.friction_range = [0.5, 1.5]
        env_cfg.domain_rand.randomize_base_mass = True
        env_cfg.domain_rand.added_mass_range = [-2.0, 2.0]
        env_cfg.domain_rand.push_robots = True
        env_cfg.domain_rand.push_interval_s = 10
        env_cfg.domain_rand.max_push_vel_xy = 1.2

        env_cfg.noise.add_noise = True
        env_cfg.noise.noise_level = 1.0

    elif stage.name == "rough_terrain":
        env_cfg.terrain.mesh_type = "trimesh"
        env_cfg.terrain.measure_heights = True
        env_cfg.terrain.num_rows = 12
        env_cfg.terrain.num_cols = 20
        env_cfg.terrain.terrain_length = 8.0
        env_cfg.terrain.terrain_width = 8.0
        # smooth slope / rough slope / stairs up / stairs down / discrete
        env_cfg.terrain.terrain_proportions = [0.25, 0.35, 0.05, 0.05, 0.30]

        env_cfg.domain_rand.randomize_friction = True
        env_cfg.domain_rand.friction_range = [0.5, 1.4]
        env_cfg.domain_rand.randomize_base_mass = True
        env_cfg.domain_rand.added_mass_range = [-1.5, 1.5]
        env_cfg.domain_rand.push_robots = True
        env_cfg.domain_rand.push_interval_s = 12
        env_cfg.domain_rand.max_push_vel_xy = 1.0

        env_cfg.noise.add_noise = True
        env_cfg.noise.noise_level = 1.0

    elif stage.name == "discrete_steps":
        env_cfg.terrain.mesh_type = "trimesh"
        env_cfg.terrain.measure_heights = True
        env_cfg.terrain.num_rows = 14
        env_cfg.terrain.num_cols = 20
        env_cfg.terrain.terrain_length = 8.0
        env_cfg.terrain.terrain_width = 8.0
        # Strong focus on stairs/discrete obstacles
        env_cfg.terrain.terrain_proportions = [0.05, 0.10, 0.35, 0.25, 0.25]

        env_cfg.domain_rand.randomize_friction = True
        env_cfg.domain_rand.friction_range = [0.45, 1.5]
        env_cfg.domain_rand.randomize_base_mass = True
        env_cfg.domain_rand.added_mass_range = [-2.0, 2.0]
        env_cfg.domain_rand.push_robots = True
        env_cfg.domain_rand.push_interval_s = 8
        env_cfg.domain_rand.max_push_vel_xy = 1.5

        env_cfg.noise.add_noise = True
        env_cfg.noise.noise_level = 1.1

    else:
        raise ValueError(f"Unsupported stage: {stage.name}")

    return env_cfg
