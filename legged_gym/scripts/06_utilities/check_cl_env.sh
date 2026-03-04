#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RSL_RL_PATH="${RSL_RL_PATH:-$CODE_ROOT/../rsl_rl_legacy_cl}"

source /home/wsl/dev/toolchains/miniconda3/etc/profile.d/conda.sh
conda activate unitree-rl

export PYTHONPATH="$CODE_ROOT:$RSL_RL_PATH:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

echo "python: $(which python)"
python -V

python - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda_available:', torch.cuda.is_available())
print('cuda_version:', torch.version.cuda)
if torch.cuda.is_available():
    print('gpu_count:', torch.cuda.device_count())
    print('gpu0:', torch.cuda.get_device_name(0))
PY

python - <<'PY'
import isaacgym
from legged_gym.envs import *
from legged_gym.utils import task_registry
print('isaacgym import: OK')
print('tasks:', list(task_registry.task_classes.keys()))
PY

echo "CL environment check passed."
