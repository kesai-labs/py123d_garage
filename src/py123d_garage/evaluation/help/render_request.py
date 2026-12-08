# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""What a closed-loop simulator must render for a checkpoint: the cameras, their smallest size and how often."""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from dataclasses import dataclass

from py123d_garage.api.abstract_policy_config import AbstractPolicyConfig
from py123d_garage.common.config_help import load_evaluation_config
from py123d_garage.config.schema.evaluation.hugsim_config import HugsimBenchmarkConfig
from py123d_garage.config.schema.evaluation.odyssey_config import OdysseyBenchmarkConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig

_BenchmarkConfig = HugsimBenchmarkConfig | OdysseyBenchmarkConfig

_BENCHMARKS: dict[str, tuple[type[_BenchmarkConfig], str]] = {
    "hugsim": (HugsimBenchmarkConfig, "evaluate_hugsim"),
    "odyssey": (OdysseyBenchmarkConfig, "evaluate_odyssey"),
}


@dataclass(frozen=True)
class RenderRequest:
    """The renders a policy reads in one benchmark."""

    camera_names: list[str]
    min_width: int | None
    min_height: int | None
    every_steps: int

    def shell_lines(self) -> list[str]:
        """
        The request as shell assignments, an empty size for full resolution.

        Returns:
            RENDER_CAMERAS, RENDER_MIN_SIZE and RENDER_EVERY_STEPS assignments.
        """
        size = f"{self.min_width}x{self.min_height}" if self.min_width and self.min_height else ""
        return [
            f"RENDER_CAMERAS={','.join(self.camera_names)}",
            f"RENDER_MIN_SIZE={size}",
            f"RENDER_EVERY_STEPS={self.every_steps}",
        ]


def policy_block(policy_config: PolicyConfig) -> AbstractPolicyConfig:
    """
    The config block of the policy the config builds.

    Args:
        policy_config: the policy config with one policy's block set.

    Returns:
        that block.

    Raises:
        ValueError: unless exactly one block is set.
    """
    blocks = [
        value
        for value in (getattr(policy_config, field.name) for field in dataclasses.fields(policy_config))
        if isinstance(value, AbstractPolicyConfig)
    ]
    if len(blocks) != 1:
        raise ValueError(f"expected one policy config block, got {len(blocks)}")
    return blocks[0]


def render_request(
    policy_config: AbstractPolicyConfig,
    dataset: str,
    step_us: int,
    replan_interval_us: int,
) -> RenderRequest:
    """
    The cameras, smallest size and render interval that serve every image the policy reads.

    The policy reads images when it replans and its past frames whole camera intervals before that, so rendering on
    every common divisor of the two serves them all; the simulator steps set the finest interval.

    Args:
        policy_config: the evaluated policy's config.
        dataset: the dataset whose cameras the benchmark serves.
        step_us: time between the simulator's steps.
        replan_interval_us: time between the policy's plans.

    Returns:
        the render request.
    """
    interval_us = math.gcd(replan_interval_us, policy_config.required_past_camera_interval_us or replan_interval_us)
    if interval_us % step_us:
        interval_us = step_us
    resolution = policy_config.required_camera_resolution.get(dataset)
    return RenderRequest(
        camera_names=[camera_id.name for camera_id in policy_config.required_cameras.get(dataset, [])],
        min_width=resolution[0] if resolution else None,
        min_height=resolution[1] if resolution else None,
        every_steps=interval_us // step_us,
    )


def main() -> None:
    """Prints the render request of a checkpoint in a benchmark as shell assignments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=sorted(_BENCHMARKS))
    parser.add_argument("checkpoint_file")
    parser.add_argument("--dataset", default="nuplan")
    args = parser.parse_args()
    config_class, config_name = _BENCHMARKS[args.benchmark]
    config = load_evaluation_config(
        config_class,
        config_name,
        args=[f"policy_config.evaluation_checkpoint_files=[{args.checkpoint_file}]"],
    )
    step_us = config.served_camera_interval_us
    assert step_us is not None, f"{args.benchmark} serves cameras"
    request = render_request(
        policy_block(config.policy_config),
        args.dataset,
        step_us=step_us,
        replan_interval_us=getattr(config, "replan_interval_us", step_us),
    )
    sys.stdout.write("\n".join(request.shell_lines()) + "\n")


if __name__ == "__main__":
    main()
