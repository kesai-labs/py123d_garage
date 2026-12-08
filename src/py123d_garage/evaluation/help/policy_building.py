# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The evaluated policy from its checkpoint."""

from __future__ import annotations

from typing import cast

from py123d_garage.api.abstract_policy import AbstractPolicy, AnyPolicy
from py123d_garage.common.config_help import build_from_string
from py123d_garage.config.schema.policy.policy_config import EvaluationPolicyConfig


def build_evaluation_policy(policy_config: EvaluationPolicyConfig) -> AnyPolicy:
    """
    The policy of the config with its checkpoint loaded.

    Args:
        policy_config: the evaluated policy and its one checkpoint.

    Returns:
        the initialized policy, on the CPU.

    Raises:
        ValueError: unless exactly one checkpoint is given; ensembles are left to downstream code.
    """
    checkpoint_files = policy_config.evaluation_checkpoint_files
    if len(checkpoint_files) != 1:
        raise ValueError(
            f"evaluation takes one checkpoint, got {len(checkpoint_files)}; ensembles are left to downstream code.",
        )
    policy = cast(AnyPolicy, build_from_string(policy_config, AbstractPolicy))
    policy.initialize(checkpoint_files[0])
    return policy
