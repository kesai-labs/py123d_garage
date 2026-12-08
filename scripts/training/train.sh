#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

# Train FlexFuser-D1 on all the training data into outputs/training/all/<time>, in one run of 45 + 45 + 15 epochs:
# pretraining, midtraining and posttraining. MODEL picks the size: vit_s (FlexFuser-D1-50M, the default), vit_b
# (FlexFuser-D1-120M) or vit_l (FlexFuser-D1-340M). Arguments like key=value override that setting.
# To continue a run that stopped, name its directory and resume from its last checkpoint:
#   RUN_DIR=<run dir> scripts/training/train.sh resume_from_last_checkpoint=true
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=18
#SBATCH --gres=gpu:8
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=48:00:00

set -euo pipefail

# Important environment variables for py123d_garage for good training performance
export PY123D_GARAGE_DATA_ROOT="${PY123D_GARAGE_DATA_ROOT:-data}"
export PY123D_GARAGE_RUNTIME_TYPE_CHECKING=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMBA_THREADING_LAYER=workqueue
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Setup batch size per GPU
_global_batch_size=256
_num_nodes="${SLURM_JOB_NUM_NODES:-1}"
_gpus_per_node="${SLURM_GPUS_ON_NODE:-$(nvidia-smi --list-gpus | wc -l)}"

# On slurm, use srun to launch the training script, otherwise just use python
_launch=(python)
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
	_launch=(srun --kill-on-bad-exit=1 python)
fi

# Optional speed-ups with the same math, uncomment to use. Custom kernels come from the optional
# py123d_garage_extensions package (pip install --no-build-isolation ./extensions), on by default where installed:
# use_extensions=false runs native torch only.
_speed_overrides=(
	# Copy the permanent cache to a fast node-local disk on first read
	# cache_mirror_root=/scratch
	# compile_mode=max-autotune
	# compile_ahead=true
	# cudnn_attention=true
)

# Train all three stages; the run keeps every seed's weights after the last epoch of each stage
"${_launch[@]}" -m py123d_garage.training.train \
	training="py123d_garage.config.presets.training.bevformer:${MODEL:-vit_s}" \
	hydra.run.dir="${RUN_DIR:-outputs/training/all/$(date +%Y.%m.%d.%H.%M.%S)}" \
	lightning_trainer_config.devices="${_gpus_per_node}" \
	lightning_trainer_config.num_nodes="${_num_nodes}" \
	dataloader_config.batch_size="$((_global_batch_size / (_gpus_per_node * _num_nodes)))" \
	dataloader_config.num_workers="${SLURM_CPUS_PER_TASK:-16}" \
	"${_speed_overrides[@]}" \
	"$@"
