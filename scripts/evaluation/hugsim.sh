#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

set -euo pipefail

# Go to the root of the repository, so that relative paths work.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# HUGSIM drives the scenarios of the tree that the HUGSIM checkout's prepare_benchmark.py built; 16 of the nuScenes
# scenarios also read the HD map of the raw nuScenes under NUSCENES_RAW, the directory with v1.0-trainval and maps.
: "${HUGSIM_DATA:?set HUGSIM_DATA to the tree prepare_benchmark.py built}"
: "${NUSCENES_RAW:?set NUSCENES_RAW to the raw nuScenes}"

# Declare input and output directories relative to py123d_garage; the checkpoint defaults to seed 0 of the last epoch of the newest training run
_run_dirs=(outputs/training/all/*/)
_checkpoint_files=("${_run_dirs[-1]%/}"/model_0_*.pth)
_checkpoint_file="${CHECKPOINT_FILE:-${_checkpoint_files[-1]}}"
[[ -f "${_checkpoint_file}" ]] || { echo "missing ${_checkpoint_file}" >&2; exit 1; }
_out_dir="$(realpath -m "${OUTPUT_DIR:-outputs/evaluation/hugsim/$(date +%F_%H-%M-%S)}")"
# GPU indices as nvidia-smi lists them, and episodes at once on each of them.
_gpus="${GPUS:-0}"
_slots=()
for _gpu in ${_gpus//,/ }; do
	_slots+=("${_gpu}:${RUNS_PER_GPU:-1}")
done

# The launcher runs the policy with this checkpoint and python, next to the checkout of lib/hugsim/tools/setup_hugsim.sh.
CHECKPOINT_FILE="$(realpath "${_checkpoint_file}")"
PY123D_GARAGE_PYTHON="$(command -v python)"
HUGSIM_ROOT="${PWD}/lib/hugsim/hugsim"
HUGSIM_AD_PY123D_GARAGE="${PWD}/src/py123d_garage/evaluation/hugsim/launch.sh"
export CHECKPOINT_FILE PY123D_GARAGE_PYTHON HUGSIM_ROOT HUGSIM_AD_PY123D_GARAGE
# With TARGET_POINTS=1 the policy reads target points on the drive that the scene was recorded on, and plans without
# navigation intent past the end of that drive. This is not a setting of the benchmark, which serves no route.
if [[ "${TARGET_POINTS:-0}" == 1 ]]; then
	export PY123D_GARAGE_HUGSIM_TARGET_POINTS=1
fi

# Render only what the policy reads, from its config: its camera on the steps it reads it, no larger than its camera
# tile. The agent serves the front camera only, which HUGSIM renders as nuPlan's without its lens, a third wider and
# taller than the image the agent warps it to (lib/hugsim/tools/nuplan_camera.yaml). FULL_RENDER=1 renders every camera
# every step at full size.
if [[ "${FULL_RENDER:-0}" != 1 ]]; then
	_render_request="$(PYTHONPATH="${PWD}/src" python -m py123d_garage.evaluation.help.render_request hugsim "${CHECKPOINT_FILE}")"
	eval "${_render_request}"
	[[ "${RENDER_CAMERAS}" == PCAM_F0 ]] || { echo "the HUGSIM agent serves PCAM_F0 only, not ${RENDER_CAMERAS}" >&2; exit 1; }
	export HUGSIM_RENDER_CAMERAS=NUPLAN_FRONT_F0 HUGSIM_RENDER_EVERY="${RENDER_EVERY_STEPS}"
	if [[ -n "${RENDER_MIN_SIZE}" ]]; then
		_min_width="${RENDER_MIN_SIZE%x*}" _min_height="${RENDER_MIN_SIZE#*x}"
		export HUGSIM_RENDER_MIN_SIZE="$(((_min_width * 4 + 2) / 3))x$(((_min_height * 4 + 2) / 3))"
	fi
fi
# The runner waits this long after an episode start before it starts the next on that GPU; HUGSIM's 45 s guards GPUs
# with little memory and left the slots mostly idle.
export HUGSIM_LOAD_HOLD_S="${HUGSIM_LOAD_HOLD_S:-5}"
# The cores split evenly over the episodes that run at once: the tracker solves within a wall-clock budget, so episodes
# that oversubscribe the cores would track their plans differently, and too few threads slow every step.
_threads=$(( $(nproc) / ${#_slots[@]} / ${RUNS_PER_GPU:-1} ))
_threads=$(( _threads > 0 ? _threads : 1 ))
export OMP_NUM_THREADS="${_threads}" MKL_NUM_THREADS="${_threads}" OPENBLAS_NUM_THREADS="${_threads}"
# One agent per episode slot keeps the policy loaded across episodes (src/py123d_garage/evaluation/hugsim/launch.sh):
# an agent per episode imported and built it for every episode, which took longer than the episode on a busy node.
# AGENT_SERVERS=0 starts an agent per episode.
if [[ "${AGENT_SERVERS:-1}" == 1 ]]; then
	PY123D_GARAGE_HUGSIM_AGENT_SERVERS="${_out_dir}/agent_servers"
	export PY123D_GARAGE_HUGSIM_AGENT_SERVERS
	rm -rf "${PY123D_GARAGE_HUGSIM_AGENT_SERVERS}"
	mkdir -p "${PY123D_GARAGE_HUGSIM_AGENT_SERVERS}"
	_server_pids=()
	for _gpu in ${_gpus//,/ }; do
		for ((_slot = 0; _slot < ${RUNS_PER_GPU:-1}; _slot++)); do
			_server="${PY123D_GARAGE_HUGSIM_AGENT_SERVERS}/${_gpu}_${_slot}"
			: >"${_server}.lock"
			CUDA_VISIBLE_DEVICES="${_gpu}" CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH="${PWD}/src:${HUGSIM_ROOT}" \
				"${PY123D_GARAGE_PYTHON}" -m py123d_garage.evaluation.hugsim.agent --serve "${_server}.port" \
				>"${_server}.log" 2>&1 &
			_server_pids+=($!)
		done
	done
	trap 'kill "${_server_pids[@]}" 2>/dev/null || true' EXIT
fi
_hugsim_python="${HUGSIM_ROOT}/.pixi/envs/default/bin/python"

# Run the first LIMIT scenarios of each of the four datasets (0: all) of the scenario set SET, the 436 of the current
# release (official436) or the 345 of the pre-challenge release (prechallenge345), rendering the cameras only, then print
# the scores. Each dataset drives with its own camera config plus nuPlan's front camera; run_benchmark.py takes one
# camera config per call, so the datasets run one after another.
_set="${SET:-official436}"
_nuplan_camera="${PWD}/lib/hugsim/tools/nuplan_camera.yaml"
cd "${HUGSIM_ROOT}"
mkdir -p "${_out_dir}/cameras"
for _dataset in kitti360 nuscenes pandaset waymo; do
	_camera_config="${_out_dir}/cameras/${_dataset}_camera.yaml"
	"${_hugsim_python}" -c 'import sys
from omegaconf import OmegaConf
OmegaConf.save(OmegaConf.merge(OmegaConf.load(sys.argv[1]), OmegaConf.load(sys.argv[2])), sys.argv[3])' \
		"configs/sim/${_dataset}_camera.yaml" "${_nuplan_camera}" "${_camera_config}"
	"${_hugsim_python}" run_benchmark.py \
		--agents py123d_garage \
		--set "${_set}" \
		--datasets "${_dataset}" \
		--slots "${_slots[@]}" \
		--limit "${LIMIT:-1}" \
		--data "${HUGSIM_DATA}" \
		--out "${_out_dir}" \
		-- --obs_channels rgb --camera_path "${_camera_config}" "$@"
done
"${_hugsim_python}" aggregate_benchmark.py --agents py123d_garage --set "${_set}" --out-root "${_out_dir}" \
	--data "${HUGSIM_DATA}" --json "${_out_dir}/summary.json"
