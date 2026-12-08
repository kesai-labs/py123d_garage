#!/bin/bash
# Installs CARLA 0.9.16 with its additional maps into lib/carla/simulators/0.9.16 and its Python client into the
# python_client directory there, then clones the standard leaderboard and its scenario runner into
# lib/carla/benchmarks/0.9.16/standard at pinned commits and applies our patches (see the header of each).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
_carla_dir="${PWD}"

# Usage: _clone <url> <commit> <name>; clones into benchmarks/0.9.16/standard/<name>, patched with
# tools/patches/0.9.16/standard/<name>.patch.
_clone() {
  local _dir="benchmarks/0.9.16/standard/$3"
  if [ ! -d "${_dir}/.git" ]; then
    git init --quiet "${_dir}"
    git -C "${_dir}" remote add origin "$1"
  fi
  git -C "${_dir}" fetch --quiet --depth=1 origin "$2"
  git -C "${_dir}" checkout --quiet --force --detach FETCH_HEAD
  git -C "${_dir}" apply "${_carla_dir}/tools/patches/0.9.16/standard/$3.patch"
}

_clone https://github.com/carla-simulator/leaderboard.git a87a3419e9d2e0d36deb25f1f26c17edee2d1420 leaderboard
_clone https://github.com/carla-simulator/scenario_runner.git d7bcaf0dee05fdfd720bda45740b8c9f11ee478a scenario_runner

mkdir -p simulators/0.9.16/Import
cd simulators/0.9.16
_url=https://carla-releases.s3.us-east-005.backblazeb2.com/Linux
wget --continue "${_url}/CARLA_0.9.16.tar.gz"
tar -xzf CARLA_0.9.16.tar.gz
wget --continue -P Import "${_url}/AdditionalMaps_0.9.16.tar.gz"
# ImportAssets.sh extracts every tarball in Import/ into this directory with `tar --keep-newer-files`, which exits 2
# over a tree a cancelled run left behind. The town check below is the real test.
bash ImportAssets.sh || true
test -d CarlaUE4/Content/Carla/Maps/Town13
rm CARLA_0.9.16.tar.gz Import/AdditionalMaps_0.9.16.tar.gz
# The client stays out of the environment, so the clients of several CARLA versions can sit side by side.
python -m pip install --no-deps --upgrade --target python_client \
  PythonAPI/carla/dist/carla-0.9.16-cp"$(python -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"-*.whl
