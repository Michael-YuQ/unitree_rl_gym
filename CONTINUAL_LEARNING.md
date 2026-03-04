# Continual Learning Pipeline (Go2, Headless)

This repo adds a clean, standalone continual-learning workflow for Unitree Go2 in Isaac Gym.

## 1. Environment

Use your existing `unitree-rl` conda env and ensure CUDA/IsaacGym are visible.

```bash
source /home/wsl/dev/toolchains/miniconda3/etc/profile.d/conda.sh
conda activate unitree-rl

# Optional but recommended: use clean legacy rsl_rl path first
export PYTHONPATH=/path/to/unitree_rl_gym_cl:/path/to/rsl_rl_legacy_cl:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
```

You can also set:

```bash
export RSL_RL_PATH=/path/to/rsl_rl_legacy_cl
```

Run quick check:

```bash
bash legged_gym/scripts/06_utilities/check_cl_env.sh
```

## 2. Train (single run)

Methods:
- `sft`: sequential fine-tuning baseline
- `ewc`: EWC only
- `er`: replay only
- `hybrid`: EWC + replay

```bash
python legged_gym/scripts/01_training/train_continual.py \
  --task go2 \
  --headless \
  --method hybrid \
  --seed 42 \
  --num_envs 4096 \
  --stage_iterations 1000 \
  --experiment_name go2_continual \
  --run_name hybrid_seed42 \
  --rl_device cuda:0
```

`--stage_iterations` accepts:
- single value: `1000` (applies to all 4 stages)
- 4 values: `800,1000,1200,1500`

Outputs are saved under:

```text
logs/continual/go2_continual/<timestamp>_<run_name>/
```

Each stage has:
- `model_<iter>.pt`
- `model_stageX_final.pt`
- `stage_summary.json`

## 3. Evaluate

```bash
python legged_gym/scripts/02_evaluation/eval_continual.py \
  --run_dir logs/continual/go2_continual/<timestamp>_<run_name> \
  --task go2 \
  --headless \
  --num_envs_eval 1024 \
  --num_eval_episodes 200 \
  --seed 42 \
  --rl_device cuda:0
```

Outputs:
- `evaluation/reward_matrix.csv` (R[i,j])
- `evaluation/success_matrix.csv`
- `evaluation/fall_matrix.csv`
- `evaluation/tracking_matrix.csv`
- `evaluation/energy_matrix.csv`
- `evaluation/continual_report.json`

`continual_report.json` includes `AA`, `BWT`, `FM`.

## 4. Batch run on dual GPUs

```bash
bash legged_gym/scripts/05_experiments/run_continual_suite.sh
```

Config via env vars:

```bash
METHODS="sft ewc er hybrid" \
SEEDS="42 123 456" \
NUM_ENVS=4096 \
STAGE_ITERS="1000" \
EVAL_EPISODES=200 \
RSL_RL_PATH=/path/to/rsl_rl_legacy_cl \
bash legged_gym/scripts/05_experiments/run_continual_suite.sh
```

## 5. Stage Definitions

Implemented in `legged_gym/continual/stages.py`:
1. `flat_ground`
2. `dynamic_physics`
3. `rough_terrain`
4. `discrete_steps`

These match the internal paper setup for sequential continual learning.
