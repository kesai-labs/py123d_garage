#!/bin/bash
# Installs CARLA 1.0 with its additional maps into lib/carla/simulators/1.0 and its Python client into the
# python_client directory there, then clones the standard leaderboard and its scenario runner into
# lib/carla/benchmarks/1.0/standard at pinned commits and applies our patches (see the header of each).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
_carla_dir="${PWD}"

# Usage: _clone <url> <commit> <name>; clones into benchmarks/1.0/standard/<name>, patched with
# tools/patches/1.0/standard/<name>.patch.
_clone() {
  local _dir="benchmarks/1.0/standard/$3"
  if [ ! -d "${_dir}/.git" ]; then
    git init --quiet "${_dir}"
    git -C "${_dir}" remote add origin "$1"
  fi
  git -C "${_dir}" fetch --quiet --depth=1 origin "$2"
  git -C "${_dir}" checkout --quiet --force --detach FETCH_HEAD
  git -C "${_dir}" apply "${_carla_dir}/tools/patches/1.0/standard/$3.patch"
}

_clone https://github.com/carla-simulator/leaderboard.git a87a3419e9d2e0d36deb25f1f26c17edee2d1420 leaderboard
_clone https://github.com/carla-simulator/scenario_runner.git d7bcaf0dee05fdfd720bda45740b8c9f11ee478a scenario_runner

mkdir -p simulators/1.0
cd simulators/1.0
_url=https://downloads.carlasim.com/Linux
wget --continue "${_url}/CARLA_1.0.tar.gz" "${_url}/AdditionalMaps_1.0.tar.gz"
tar -xzf CARLA_1.0.tar.gz --strip-components=1
python Tools/carla_pack.py install AdditionalMaps_1.0.tar.gz --server .
rm CARLA_1.0.tar.gz AdditionalMaps_1.0.tar.gz
# The client stays out of the environment, so the clients of several CARLA versions can sit side by side.
python -m pip install --no-deps --upgrade --target python_client \
  PythonAPI/carla/dist/carla-1.0-cp"$(python -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"-*.whl
