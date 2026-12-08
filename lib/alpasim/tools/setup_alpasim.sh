#!/bin/bash

set -euo pipefail

ALPASIM_COMMIT="e121e59141dc391f6c295513d6dadc840a419149"

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
_garage_root="$PWD"

# 1. Clone the Alpasim repo
if [ ! -d lib/alpasim/alpasim/.git ]; then
  git clone --branch e2e_challenge https://github.com/NVlabs/alpasim.git lib/alpasim/alpasim
fi
cd lib/alpasim/alpasim
git remote set-url origin https://github.com/NVlabs/alpasim.git
git fetch --quiet origin e2e_challenge
git checkout --quiet -- .
git checkout --quiet --detach "${ALPASIM_COMMIT}"
git --no-pager log -1 --format='%h %ad %s' --date=short

# 2. Apply our patches to the simulator (see the header of each) to the clean checkout: an edit made by hand does not
# survive a setup
for _patch in "${_garage_root}"/lib/alpasim/tools/patches/*.patch; do
  git apply "${_patch}"
done

# 3. Install the Alpasim's virtual environment
uv sync --extra all
# uv rebuilds alpasim_grpc, whose build hook compiles the protos, only when src/grpc/pyproject.toml changes.
uv run --no-sync compile-protos

# 4. Install py123d_garage into the Alpasim's virtual environment
# Alpasim's pyproject holds back packages younger than 3 days; py123d is exempt, so a new pin installs at once.
uv pip install --python .venv/bin/python --exclude-newer-package "py123d=$(date -u +%FT%TZ)" -e "${_garage_root}"
uv run python -c "import py123d_garage.evaluation.alpasim.evaluate"
