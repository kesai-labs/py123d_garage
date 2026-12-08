#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

set -euo pipefail

# Go to the root of the repository, so that relative paths work.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# NavSafe drives the 280 scenario bundles of its download, with the actor assets and gait banks its edits insert. The
# renderer opens them by the paths the evaluator resolves, so both see the download's real path.
: "${NAVSAFE_DATA_ROOT:?set NAVSAFE_DATA_ROOT to the NavSafe download, with full_test, asset and gait_bank}"
NAVSAFE_DATA_ROOT="$(realpath "${NAVSAFE_DATA_ROOT}")"

# Declare input and output directories relative to py123d_garage; the checkpoint defaults to seed 0 of the last epoch of the newest training run
_run_dirs=(outputs/training/all/*/)
_checkpoint_files=("${_run_dirs[-1]%/}"/model_0_*.pth)
_checkpoint_file="$(realpath "${CHECKPOINT_FILE:-${_checkpoint_files[-1]}}")"
[[ -f "${_checkpoint_file}" ]] || { echo "missing ${_checkpoint_file}" >&2; exit 1; }
_out_dir="$(realpath -m "${OUTPUT_DIR:-outputs/evaluation/navsafe/$(date +%F_%H-%M-%S)}")"
# GPU indices as nvidia-smi lists them, and lanes of the sweep on each: a lane is a renderer and one episode at a time.
IFS=, read -r -a _gpus <<<"${GPUS:-0}"
_lane_gpus=()
for _gpu in "${_gpus[@]}"; do
	for ((_run = 0; _run < ${RUNS_PER_GPU:-1}; _run++)); do
		_lane_gpus+=("${_gpu}")
	done
done
# The cores split evenly over the lanes; uncapped, every lane's torch and numpy spawned a thread per core.
_threads=$(($(nproc) / ${#_lane_gpus[@]}))
_threads=$((_threads > 0 ? _threads : 1))
export OMP_NUM_THREADS="${_threads}" MKL_NUM_THREADS="${_threads}" OPENBLAS_NUM_THREADS="${_threads}"
_navsafe_root="${PWD}/lib/navsafe/navsafe"
mkdir -p "${_out_dir}/renderer_logs"

# The adapter of lib/navsafe/plugin runs the policy in this environment, from this checkout's sources, next to the
# checkout and environment of lib/navsafe/tools/setup_navsafe.sh.
PY123D_GARAGE_PYTHON="$(command -v python)"
PY123D_GARAGE_SRC="${PWD}/src"
NAVSAFE_PYTHON="${_navsafe_root}/.venv/bin/python"
NAVSAFE_OUT_ROOT="${_out_dir}"
NAVSAFE_EVAL_SEED="${EVAL_SEED:-0}"
export PY123D_GARAGE_PYTHON PY123D_GARAGE_SRC NAVSAFE_DATA_ROOT NAVSAFE_PYTHON NAVSAFE_OUT_ROOT NAVSAFE_EVAL_SEED
# With TARGET_POINTS=1 the policy reads target points on the route that the scenario's full nuPlan log drove.
if [[ "${TARGET_POINTS:-0}" == 1 ]]; then
	export PY123D_GARAGE_NAVSAFE_EGO_ROUTES="${PWD}/lib/navsafe/tools/ego_routes.npz"
fi

# Without RENDERER_SQSH, NavSafe starts a docker renderer per scenario (needs NGC_ENV_FILE). With the NRE image's
# enroot .sqsh file, each lane gets one renderer for all scenarios, an srun step of this Slurm job through pyxis.
_renderer_pids=()
trap 'kill "${_renderer_pids[@]}" 2>/dev/null || true' EXIT
if [[ -n "${RENDERER_SQSH:-}" ]]; then
	_harmonizer_cache="$(realpath -m "${HARMONIZER_CACHE:-${HOME}/.cache/navsafe/harmonizer}")"
	mkdir -p "${_harmonizer_cache}"
	_nre_runfiles=/app/internal/scripts/pycena/runtime/pycena_nrm_full.runfiles
	# Steps starting together would each unpack the image, so its one named container is created first.
	srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none --container-image="${RENDERER_SQSH}" \
		--container-name=navsafe_nre true
	for _lane in "${!_lane_gpus[@]}"; do
		# The image's launcher finds its runfiles only through RUNFILES_DIR, and the host's HOME is not in the container.
		srun --overlap --nodes=1 --ntasks=1 --cpu-bind=none --container-image="${RENDERER_SQSH}" \
			--container-name=navsafe_nre:no_exec --container-writable \
			--container-mounts="${NAVSAFE_DATA_ROOT}:${NAVSAFE_DATA_ROOT}:ro,${_harmonizer_cache}:${_harmonizer_cache}" \
			--container-workdir="${_nre_runfiles}/_main" \
			--output="${_out_dir}/renderer_logs/lane_${_lane}.log" \
			bash -c "export CUDA_VISIBLE_DEVICES=${_lane_gpus[${_lane}]} HOME=/tmp XDG_CACHE_HOME=/tmp/.cache OMP_NUM_THREADS=1 \
				RUNFILES_DIR=${_nre_runfiles} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; \
				exec /app/internal/scripts/pycena/runtime/pycena_nrm_full serve-grpc --host 127.0.0.1 \
				--port $((8080 + _lane)) --enable-editing-actors --renderer default --cache-size 4 \
				--enable-harmonizer --harmonizer-cache ${_harmonizer_cache} \
				--artifact-glob '${NAVSAFE_DATA_ROOT}/full_test/*/*.usdz'" &
		_renderer_pids+=($!)
	done
fi

# Run the lanes, each on every n-th scenario of the sweep: the 280 bundles, edited where their frozen recipe inserts
# actors, with NavSafe's protocol (semi-reactive traffic, LQR tracking, 2 Hz replanning, contact ends the episode).
_lane_pids=()
for _lane in "${!_lane_gpus[@]}"; do
	(
		export NAVSAFE_SHARD="${_lane}/${#_lane_gpus[@]}" NAVSAFE_GPU="${_lane_gpus[${_lane}]}"
		if [[ -n "${RENDERER_SQSH:-}" ]]; then
			export NAVSAFE_RENDERER=existing NUREC_GRPC_HOST=127.0.0.1 NUREC_GRPC_PORT=$((8080 + _lane))
			# The renderer indexes every bundle before it opens its port.
			until (exec 3<>"/dev/tcp/127.0.0.1/${NUREC_GRPC_PORT}") 2>/dev/null; do
				kill -0 "${_renderer_pids[${_lane}]}" 2>/dev/null || { echo "renderer of lane ${_lane} exited" >&2; exit 1; }
				sleep 10
			done
		else
			export NAVSAFE_RENDERER=docker NAVSAFE_RENDER_GPU="${NAVSAFE_GPU}" NUREC_PORT=$((8088 + _lane))
		fi
		"${_navsafe_root}/.venv/bin/navsafe" benchmark py123d_garage "${_checkpoint_file}" "$@"
	) >"${_out_dir}/lane_${_lane}.log" 2>&1 &
	_lane_pids+=($!)
done
_failed_lanes=0
for _pid in "${_lane_pids[@]}"; do
	wait "${_pid}" || _failed_lanes=$((_failed_lanes + 1))
done

# Summarize the scored episodes of all lanes, then fail if a lane left scenarios unscored.
"${_navsafe_root}/.venv/bin/navsafe" report --run "${_out_dir}"
((_failed_lanes == 0)) || { echo "${_failed_lanes} lane(s) left scenarios unscored" >&2; exit 1; }
