#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RSL_RL_PATH="${RSL_RL_PATH:-$CODE_ROOT/../rsl_rl_legacy_cl}"

source /home/wsl/dev/toolchains/miniconda3/etc/profile.d/conda.sh
conda activate unitree-rl

export PYTHONPATH="$CODE_ROOT:$RSL_RL_PATH:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

# Default experiment knobs (tune on server)
METHODS=${METHODS:-"sft ewc er hybrid"}
SEEDS=${SEEDS:-"42 123 456"}
NUM_ENVS=${NUM_ENVS:-4096}
STAGE_ITERS=${STAGE_ITERS:-"1000"}
EVAL_EPISODES=${EVAL_EPISODES:-200}

# Use both GPUs by alternating jobs.
GPUS=(0 1)
GPU_IDX=0

echo "CODE_ROOT=$CODE_ROOT"
echo "RSL_RL_PATH=$RSL_RL_PATH"
echo "METHODS=$METHODS"
echo "SEEDS=$SEEDS"
echo "NUM_ENVS=$NUM_ENVS"
echo "STAGE_ITERS=$STAGE_ITERS"

auto_wait() {
  local limit=$1
  while [ "$(jobs -rp | wc -l)" -ge "$limit" ]; do
    sleep 5
  done
}

for method in $METHODS; do
  for seed in $SEEDS; do
    gpu=${GPUS[$GPU_IDX]}
    GPU_IDX=$(( (GPU_IDX + 1) % ${#GPUS[@]} ))

    auto_wait 2

    (
      set -euo pipefail
      export CUDA_VISIBLE_DEVICES="$gpu"
      echo "[START] method=$method seed=$seed gpu=$gpu"

      python "$CODE_ROOT/legged_gym/scripts/01_training/train_continual.py" \
        --task go2 \
        --headless \
        --method "$method" \
        --seed "$seed" \
        --num_envs "$NUM_ENVS" \
        --stage_iterations "$STAGE_ITERS" \
        --experiment_name "go2_continual" \
        --run_name "${method}_seed${seed}" \
        --rl_device cuda:0

      latest_run=$(ls -dt "$CODE_ROOT/logs/continual/go2_continual"/*"${method}_seed${seed}" | head -n 1)

      python "$CODE_ROOT/legged_gym/scripts/02_evaluation/eval_continual.py" \
        --run_dir "$latest_run" \
        --task go2 \
        --headless \
        --num_envs_eval 1024 \
        --num_eval_episodes "$EVAL_EPISODES" \
        --seed "$seed" \
        --rl_device cuda:0

      echo "[DONE] method=$method seed=$seed gpu=$gpu run=$latest_run"
    ) &
  done
done

wait

echo "All continual experiments finished."
