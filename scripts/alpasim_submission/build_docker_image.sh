#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

set -euo pipefail

# Go to the root of the repository, so that relative paths work.
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Declare the checkpoint and the sensor rig baked into the image, the image tag, and the driver settings it bakes in.
# DRIVER_OVERRIDES holds space-separated driver settings, e.g. "route_memory=true extrapolate_route=true".
# The checkpoint defaults to seed 0 of the last epoch of the newest training run, and the rig to the one that run wrote for the TRACK's
# dataset: NuRec for pai, nuPlan for nuplan.
_run_dirs=(outputs/training/all/*/)
_checkpoint_files=("${_run_dirs[-1]%/}"/model_0_*.pth)
_checkpoint_file="$(realpath "${CHECKPOINT_FILE:-${_checkpoint_files[-1]}}")"
_sensor_rig_dataset=nurec
[[ "${TRACK:-pai}" == nuplan ]] && _sensor_rig_dataset=nuplan
_sensor_rig_file="$(realpath "${SENSOR_RIG_FILE:-$(dirname "${_checkpoint_file}")/sensor_rig_${_sensor_rig_dataset}.yaml}")"
_tag="${TAG:-dev}"

# Stage the checkpoint as model_0.pth next to its config.yaml, and build the alpasim gRPC wheel the image installs
_stage="$(mktemp -d)"
_wheels="$(mktemp -d)"
trap 'rm -rf "${_stage}" "${_wheels}"' EXIT
cp "${_checkpoint_file}" "${_stage}/model_0.pth"
cp "$(dirname "${_checkpoint_file}")/config.yaml" "${_stage}/config.yaml"
(cd lib/alpasim/alpasim/src/grpc && uv build --wheel --out-dir "${_wheels}")

# Build the image py123d-garage-ltfv6:TAG from this checkout, the checkpoint and the rig
docker buildx build \
	-f lib/alpasim/tools/submission.Dockerfile \
	--build-context run="${_stage}" \
	--build-context rig="$(dirname "${_sensor_rig_file}")" \
	--build-context wheels="${_wheels}" \
	--build-arg CHECKPOINT_FILES="[/opt/checkpoint/model_0.pth]" \
	--build-arg SENSOR_RIG_FILE="$(basename "${_sensor_rig_file}")" \
	--build-arg GIT_HASH="$(git rev-parse --short HEAD)" \
	--build-arg DRIVER_OVERRIDES="${DRIVER_OVERRIDES:-}" \
	--label org.opencontainers.image.source=https://github.com/kesai-labs/py123d_garage \
	-t "py123d-garage-ltfv6:${_tag}" \
	.
