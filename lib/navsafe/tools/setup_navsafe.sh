#!/bin/bash

set -euo pipefail

NAVSAFE_COMMIT="8f19c4e04ebb021976a9a2d5f9c13c7fc1c9b322"

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
_garage_root="$PWD"

# 1. Clone the NavSafe repo; its submodules are the code of its VLA baselines, which we do not need.
if [ ! -d lib/navsafe/navsafe/.git ]; then
  git clone https://github.com/VAIL-UCLA/NavSafe-infty.git lib/navsafe/navsafe
fi
cd lib/navsafe/navsafe
git checkout --quiet -- .
git cat-file -e "${NAVSAFE_COMMIT}^{commit}" 2>/dev/null || git fetch --quiet origin
git checkout --quiet --detach "${NAVSAFE_COMMIT}"
git --no-pager log -1 --format='%h %ad %s' --date=short

# 2. Install NavSafe's locked environment, then the adapter that runs our policy
uv sync --locked --python 3.12
uv pip install --python .venv/bin/python --no-deps -e "${_garage_root}/lib/navsafe/plugin"
