# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The planner's queries and its context position embeddings start uniform in [0, 1] or small, each by its setting."""

from __future__ import annotations

import torch
from torch import nn

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import PlanningConfig
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder import (
    PlanningContextEncoder,
    init_query_,
)


def test_without_a_std_the_start_is_uniform_and_with_one_it_is_zero_mean() -> None:
    torch.manual_seed(0)
    uniform, normal = nn.Parameter(torch.empty(64, 256)), nn.Parameter(torch.empty(64, 256))
    init_query_(uniform, None)
    init_query_(normal, 0.02)
    assert float(uniform.min()) >= 0.0
    assert abs(float(uniform.mean()) - 0.5) < 0.01
    assert abs(float(normal.mean())) < 0.001
    assert abs(float(normal.std()) - 0.02) < 0.001


def test_the_status_position_embedding_follows_the_setting() -> None:
    torch.manual_seed(0)
    offsets_us = uniform_offsets_us(500_000, 4_000_000)
    small = PlanningContextEncoder(
        64,
        BevformerConfig(
            trajectory_offsets_us=offsets_us,
            planning_config=PlanningConfig(context_position_embedding_init_std=0.02),
        ),
    )
    uniform = PlanningContextEncoder(
        64,
        BevformerConfig(
            trajectory_offsets_us=offsets_us,
            planning_config=PlanningConfig(context_position_embedding_init_std=None),
        ),
    )
    queries_small = PlanningContextEncoder(
        64,
        BevformerConfig(trajectory_offsets_us=offsets_us, planning_config=PlanningConfig(query_init_std=0.02)),
    )
    assert float(small.status_pos_embedding.detach().abs().max()) < 0.2
    assert float(uniform.status_pos_embedding.mean()) > 0.3
    # The queries' setting leaves the context position embeddings alone, at their uniform default.
    assert float(queries_small.status_pos_embedding.mean()) > 0.3
