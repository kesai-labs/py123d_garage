# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Runs the leaderboard evaluator of a CARLA build in lib/carla with one of our agents."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

LOG = logging.getLogger(__name__)

_CARLA_LIB_DIR = Path(__file__).resolve().parents[3] / "lib" / "carla"


def run_leaderboard(
    *,
    carla_version: str,
    agent_file: Path,
    routes_file: str,
    output_dir: Path,
    config_arguments: list[str],
    ego_blueprint: str,
    port: int,
    traffic_manager_port: int,
    timeout_s: float,
    resume: bool,
    background_traffic: bool,
) -> None:
    """
    Drives a routes file and exits the process when a route failed.

    Args:
        carla_version: names the simulator under lib/carla/simulators and its benchmarks under lib/carla/benchmarks.
        agent_file: the leaderboard agent's module.
        routes_file: leaderboard routes XML.
        output_dir: the run dir; the agent replays the config there, and results.json is written into it.
        config_arguments: the command line's overrides, handed to the agent through PY123D_GARAGE_CONFIG.
        ego_blueprint: blueprint of the ego vehicle.
        port: TCP port of the CARLA server.
        traffic_manager_port: TCP port of the CARLA traffic manager.
        timeout_s: CARLA client timeout in seconds.
        resume: continues an earlier run from the results.json in the output dir.
        background_traffic: lets the leaderboard spawn its Traffic Manager traffic.
    """
    benchmark_dir = _CARLA_LIB_DIR / "benchmarks" / carla_version / "standard"
    leaderboard_root = benchmark_dir / "leaderboard"
    scenario_runner_root = benchmark_dir / "scenario_runner"
    simulator_dir = _CARLA_LIB_DIR / "simulators" / carla_version
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": os.pathsep.join(
                [
                    str(simulator_dir / "python_client"),
                    # The scenario runner imports the agents package that ships next to the client.
                    str(simulator_dir / "PythonAPI" / "carla"),
                    str(leaderboard_root),
                    str(scenario_runner_root),
                    environment.get("PYTHONPATH", ""),
                ],
            ),
            "SCENARIO_RUNNER_ROOT": str(scenario_runner_root),
            "PY123D_GARAGE_CONFIG": " ".join([*config_arguments, f"hydra.run.dir={output_dir}"]),
            "PYTHONUNBUFFERED": "1",
        },
    )
    command = [
        sys.executable,
        str(leaderboard_root / "leaderboard" / "leaderboard_evaluator.py"),
        "--routes",
        str(Path(routes_file).absolute()),
        "--agent",
        str(agent_file),
        "--agent-config",
        "",
        "--checkpoint",
        str(output_dir / "results.json"),
        "--track",
        "MAP",
        "--port",
        str(port),
        "--traffic-manager-port",
        str(traffic_manager_port),
        "--timeout",
        str(timeout_s),
        # The evaluator parses this with type=bool, where any non-empty string is True.
        "--resume",
        "1" if resume else "",
        "--ego-blueprint",
        ego_blueprint,
        "--background-traffic",
        "1" if background_traffic else "0",
    ]
    LOG.info(f"Running: {' '.join(command)}")
    returncode = subprocess.run(command, env=environment, check=False).returncode
    if returncode != 0:
        LOG.error(f"Leaderboard evaluator exited with code {returncode}")
        sys.exit(returncode)
    # The evaluator exits with 0 when the agent crashed; the route's record carries the failure.
    records = json.loads((output_dir / "results.json").read_text())["_checkpoint"]["records"]
    failed_statuses = [record["status"] for record in records if record["status"].startswith("Failed")]
    if failed_statuses:
        LOG.error(f"Routes failed: {failed_statuses}")
        sys.exit(1)
    LOG.info(f"Saved results to {output_dir / 'results.json'}")
