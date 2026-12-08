#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

set -euo pipefail

# Go to the root of the repository, so that relative paths work.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Odyssey drives the scenes under ODYSSEY_SCENES_ROOT on the nuPlan maps v1.1 under NUPLAN_MAPS_ROOT, the directory with nuplan-maps-v1.0.json.
: "${ODYSSEY_SCENES_ROOT:?set ODYSSEY_SCENES_ROOT to the download of ADRLAB/odyssey-scenes}"
: "${NUPLAN_MAPS_ROOT:?set NUPLAN_MAPS_ROOT to the nuPlan maps v1.1}"

# Declare input and output directories relative to py123d_garage; the checkpoint defaults to seed 0 of the last epoch of the newest training run
_run_dirs=(outputs/training/all/*/)
_checkpoint_files=("${_run_dirs[-1]%/}"/model_0_*.pth)
_checkpoint_file="${CHECKPOINT_FILE:-${_checkpoint_files[-1]}}"
[[ -f "${_checkpoint_file}" ]] || { echo "missing ${_checkpoint_file}" >&2; exit 1; }
_agent_config="$(realpath src/py123d_garage/evaluation/odyssey/configs/garage_transfuser.yaml)"
_out_dir="$(realpath -m "${OUTPUT_DIR:-outputs/evaluation/odyssey/$(date +%F_%H-%M-%S)}")"
# GPU indices as nvidia-smi lists them, and simulations at once on each of them.
_gpus="${GPUS:-0}"
_runs_per_gpu="${RUNS_PER_GPU:-1}"

# The agent config reads the checkpoint and the python that runs the policy from these.
CHECKPOINT_FILE="$(realpath "${_checkpoint_file}")"
PY123D_GARAGE_PYTHON="$(command -v python)"
export CHECKPOINT_FILE PY123D_GARAGE_PYTHON
# With TARGET_POINTS=0 the policy reads no target points and plans without navigation intent.
if [[ "${TARGET_POINTS:-1}" == 0 ]]; then
	export PY123D_GARAGE_ODYSSEY_TARGET_POINTS=0
fi

# Render only what the policy reads, from its config: its cameras on the ticks it reads them, no larger than its camera
# tile but no smaller than the Fixer's 1024 x 576, which restores every frame.
_render_request="$(PYTHONPATH="${PWD}/src" python -m py123d_garage.evaluation.help.render_request odyssey "${CHECKPOINT_FILE}")"
eval "${_render_request}"
export ODYSSEY_RENDER_EVERY="${RENDER_EVERY_STEPS}"
if [[ -n "${RENDER_MIN_SIZE}" ]]; then
	_min_width="${RENDER_MIN_SIZE%x*}" _min_height="${RENDER_MIN_SIZE#*x}"
	export ODYSSEY_RENDER_MIN_SIZE="$((_min_width > 1024 ? _min_width : 1024))x$((_min_height > 576 ? _min_height : 576))"
fi
# The Fixer keeps its GPU memory between frames instead of freeing it after each, with identical output.
export ODYSSEY_FIXER_EMPTY_CACHE=0

# Odyssey's shell environment, over the checkout and environments of lib/odyssey/tools/setup_odyssey.sh.
export ODYSSEY_ROOT="${PWD}/lib/odyssey/odyssey"
export ODYSSEY_RUNTIME_ROOT="${PWD}/lib/odyssey/runtime"
export ODYSSEY_SIM_PY="${ODYSSEY_RUNTIME_ROOT}/envs/simulator/bin/python"
export ODYSSEY_FIXER_ROOT="${ODYSSEY_ROOT}/OdysseyRenderer/fixer"
export ODYSSEY_FIXER_PY="${ODYSSEY_RUNTIME_ROOT}/fixer/bin/python"
export CUDA_HOME="${ODYSSEY_RUNTIME_ROOT}/cuda-12.8"
export PATH="${ODYSSEY_RUNTIME_ROOT}/envs/simulator/bin:${CUDA_HOME}/bin:${PATH}"
export PYTHONPATH="${ODYSSEY_ROOT}/OdysseyBenchmark:${ODYSSEY_ROOT}/OdysseyRenderer:${ODYSSEY_ROOT}/OdysseyTrafficAgent:${ODYSSEY_ROOT}/OdysseyBenchmark/odyssey_bridge:${ODYSSEY_ROOT}/third_party/nvdiffrast"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
TORCH_CUDA_ARCH_LIST="$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader)"
export TORCH_CUDA_ARCH_LIST
# gsplat compiles its kernels here during the first episode, with the compiler setup_odyssey.sh picked: the system's,
# since the simulator loads the system's C++ runtime, which a newer compiler's build cannot link against, or the gcc 13
# it installed where the system's is newer than CUDA 12.8 accepts. A conda env's activation puts a second -ccbin into
# NVCC_PREPEND_FLAGS, which nvcc refuses.
export TORCH_EXTENSIONS_DIR="${ODYSSEY_RUNTIME_ROOT}/torch_extensions_${TORCH_CUDA_ARCH_LIST}"
_gxx="${ODYSSEY_RUNTIME_ROOT}/gcc/bin/x86_64-conda-linux-gnu-g++"
if [[ -x "${_gxx}" ]]; then
	export CC="${_gxx%g++}gcc" CXX="${_gxx}"
else
	export CC=/usr/bin/gcc CXX=/usr/bin/g++
fi
unset NVCC_PREPEND_FLAGS NVCC_APPEND_FLAGS
export TMPDIR="${ODYSSEY_RUNTIME_ROOT}/tmp"
# The Fixer's checkpoint is a full pickle.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# The simulator's numpy 1.23 bundles an OpenBLAS whose AVX-512 kernels return wrong pseudo-inverses on Sapphire Rapids
# CPUs; the controller's speed fit then commands accelerations of thousands of m/s^2.
export OPENBLAS_CORETYPE=Haswell
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
mkdir -p "${TMPDIR}"

# gsplat builds its kernels on its first import, and first deletes its build directory unless a finished build is in
# it, so simulations starting together delete each other's build. Build it here once, one job at a time.
mkdir -p "${TORCH_EXTENSIONS_DIR}"
flock "${TORCH_EXTENSIONS_DIR}/build.lock" "${ODYSSEY_SIM_PY}" -c "import gsplat.cuda._backend"

# Every simulation running at once needs its own copy of the maps.
_map_slots="$(bash "${ODYSSEY_ROOT}/OdysseyBenchmark/scripts/make_map_slots.sh" \
	"${NUPLAN_MAPS_ROOT}" "${ODYSSEY_RUNTIME_ROOT}/maps" "${_gpus}" "${_runs_per_gpu}")"

# One Fixer service per simulation slot keeps the model loaded across runs (lib/odyssey/tools/fixer_pool.patch): a
# Fixer per run read its 5 GB of weights and started for about a minute on a busy node.
cd "${ODYSSEY_ROOT}"
export ODYSSEY_FIXER_POOL="${_out_dir}/fixer_pool"
rm -rf "${ODYSSEY_FIXER_POOL}"
mkdir -p "${ODYSSEY_FIXER_POOL}"
_fixer_checkpoint="$("${ODYSSEY_SIM_PY}" -c 'from odyssey_runtime.launch import RESTORER
from odyssey_renderer.omnire.restorer_client import _preset_paths
print(_preset_paths(RESTORER)[1])')"
_fixer_pids=()
for _gpu in ${_gpus//,/ }; do
	for ((_slot = 0; _slot < _runs_per_gpu; _slot++)); do
		_fixer="${ODYSSEY_FIXER_POOL}/${_gpu}_${_slot}"
		_port="$("${ODYSSEY_SIM_PY}" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
		: >"${_fixer}.lock"
		env -u LD_LIBRARY_PATH -u PYTHONHOME -u TORCH_EXTENSIONS_DIR -u TORCH_CUDA_ARCH_LIST -u CUDA_HOME \
			CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${_gpu}" PYTHONPATH="${ODYSSEY_FIXER_ROOT}/shims" \
			FIXER_MODELS_DIR="${ODYSSEY_FIXER_ROOT}/models" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 \
			"${ODYSSEY_FIXER_PY}" "${ODYSSEY_FIXER_ROOT}/fixer_server.py" --host 127.0.0.1 --port "${_port}" \
			--checkpoint "${_fixer_checkpoint}" --src-dir "${ODYSSEY_FIXER_ROOT}/src" --label pool \
			>"${_fixer}.log" 2>&1 &
		_fixer_pids+=($!)
		echo "http://127.0.0.1:${_port} $!" >"${_fixer}.url"
	done
done
trap 'kill "${_fixer_pids[@]}" 2>/dev/null || true' EXIT

# Run the scenes (debug: three, mini: 30, all: the benchmark's 100) in both traffic modes, then print the results sheet.
"${ODYSSEY_SIM_PY}" -m odyssey_runtime eval \
	--agent "${_agent_config}" \
	--gpus "${_gpus}" \
	--runs-per-gpu "${_runs_per_gpu}" \
	--map-slots "${_map_slots}" \
	--scenes "${SCENES:-debug}" \
	--output "${_out_dir}" \
	"$@"
"${ODYSSEY_SIM_PY}" OdysseyBenchmark/tools/merge_results.py -f "${_out_dir}"
