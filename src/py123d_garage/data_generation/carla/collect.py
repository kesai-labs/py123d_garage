# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Drives a leaderboard routes file with the expert and writes 123D logs, on a CARLA build in lib/carla."""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from py123d_garage.carla_help.leaderboard import run_leaderboard
from py123d_garage.common.config_help import (
    CONFIG_PATH,
    finalize,
    hydra_overrides,
    register_schema,
    run_dir,
    save_config,
)
from py123d_garage.common.logging_setup import setup_logging
from py123d_garage.config.schema.data_generation.carla_config import CarlaDataGenerationConfig

LOG = logging.getLogger(__name__)

_AGENT_FILE = Path(__file__).resolve().parent / "expert" / "expert_agent.py"


register_schema("collect_carla", CarlaDataGenerationConfig)


@hydra.main(config_path=str(CONFIG_PATH), config_name="collect_carla", version_base=None)
def main(cfg: DictConfig) -> None:
    """Main entrypoint for collecting one CARLA routes file."""
    setup_logging()
    config_arguments = hydra_overrides()
    config = finalize(cfg, CarlaDataGenerationConfig)
    save_config(config)
    LOG.info(f"Path where the run's results are stored: {run_dir()}")
    LOG.info(f"Path where the logs are written: {config.data_root}")
    run_leaderboard(
        carla_version=config.carla_version,
        agent_file=_AGENT_FILE,
        routes_file=config.routes_file,
        output_dir=run_dir(),
        config_arguments=config_arguments,
        ego_blueprint=config.ego_blueprint,
        port=config.port,
        traffic_manager_port=config.traffic_manager_port,
        timeout_s=config.timeout_s,
        resume=config.resume,
        # The expert brings its own traffic.
        background_traffic=False,
    )


if __name__ == "__main__":
    main()
