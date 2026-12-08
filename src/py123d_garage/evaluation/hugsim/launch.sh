#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

# HUGSIM's closed_loop.py runs this with the CUDA device and the episode folder of one episode.
set -euo pipefail

# With PY123D_GARAGE_HUGSIM_AGENT_SERVERS set, agents that hugsim.sh started keep their policy loaded across episodes:
# a <gpu>_<slot>.lock and .port per agent there. This launcher locks an idle agent of its GPU, hands it the episode
# folder and waits until the agent answers that the episode ended; the lock goes with this launcher.
_servers_dir="${PY123D_GARAGE_HUGSIM_AGENT_SERVERS:-}"
if [[ -n "${_servers_dir}" ]]; then
	while true; do
		for _lock_file in "${_servers_dir}/${CUDA_VISIBLE_DEVICES}"_*.lock; do
			exec {_lock_fd}>"${_lock_file}"
			if flock --nonblock "${_lock_fd}"; then
				_port_file="${_lock_file%.lock}.port"
				until [[ -f "${_port_file}" ]]; do
					sleep 1
				done
				exec {_connection_fd}<>"/dev/tcp/127.0.0.1/$(<"${_port_file}")"
				printf '%s\n' "$2" >&"${_connection_fd}"
				read -r _ <&"${_connection_fd}" || true
				exit 0
			fi
			exec {_lock_fd}>&-
		done
		sleep 1
	done
fi

# The policy runs in the py123d_garage environment, from the checkout this launcher is in. The simulator's PYTHONPATH
# would shadow its modules, so only the HUGSIM checkout's agent protocol (agents/client.py) joins it.
_src_dir="$(realpath "$(dirname "${BASH_SOURCE[0]}")/../../..")"
PYTHONPATH="${_src_dir}:${HUGSIM_ROOT}" exec "${PY123D_GARAGE_PYTHON}" -m py123d_garage.evaluation.hugsim.agent "$@"
