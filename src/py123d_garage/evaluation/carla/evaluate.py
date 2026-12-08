# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Drives a leaderboard routes file with a garage policy, on a CARLA build in lib/carla."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import hydra
from omegaconf import DictConfig

from py123d_garage.api.abstract_policy import AbstractPolicy, AnyPolicy
from py123d_garage.carla_help.leaderboard import run_leaderboard
from py123d_garage.common.config_help import (
    CONFIG_PATH,
    build_from_string,
    finalize_evaluation,
    hydra_overrides,
    register_schema,
    run_dir,
    save_config,
)
from py123d_garage.common.config_help.preset_handling import call_preset
from py123d_garage.common.logging_setup import setup_logging
from py123d_garage.config.schema.data_generation.carla_config import CarlaRigConfig
from py123d_garage.config.schema.evaluation.carla_config import CarlaBenchmarkConfig

LOG = logging.getLogger(__name__)

_AGENT_FILE = Path(__file__).resolve().parent / "agent.py"


register_schema("evaluate_carla", CarlaBenchmarkConfig)


@hydra.main(config_path=str(CONFIG_PATH), config_name="evaluate_carla", version_base=None)
def main(cfg: DictConfig) -> None:
    """Main entrypoint for evaluating a policy on one CARLA routes file."""
    setup_logging()
    config_arguments = hydra_overrides()
    benchmark_config: CarlaBenchmarkConfig = finalize_evaluation(cfg, CarlaBenchmarkConfig, config_arguments)
    save_config(benchmark_config)
    LOG.info(f"Path where all results are stored: {run_dir()}")

    policy = cast(AnyPolicy, build_from_string(benchmark_config.policy_config, AbstractPolicy))
    policy.verify_contract(benchmark_config=benchmark_config)

    rig_config = cast(CarlaRigConfig, call_preset(benchmark_config.rig_preset))
    run_leaderboard(
        carla_version=rig_config.carla_version,
        agent_file=_AGENT_FILE,
        routes_file=benchmark_config.routes_file,
        output_dir=run_dir(),
        config_arguments=config_arguments,
        ego_blueprint=rig_config.ego_blueprint,
        port=benchmark_config.port,
        traffic_manager_port=benchmark_config.traffic_manager_port,
        timeout_s=benchmark_config.timeout_s,
        resume=benchmark_config.resume,
        background_traffic=benchmark_config.expert_traffic_weights_file is None,
    )


if __name__ == "__main__":
    main()
