# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""normalize_condition_tokens ends the speed, target point and ego history encoders in a LayerNorm, or in none."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import PlanningConditioningConfig, PlanningConfig
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder import PlanningContextEncoder


def _context_encoder(
    normalize: bool,
    hidden_dim: int | None = 64,
) -> PlanningContextEncoder:
    config = BevformerConfig(
        trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        planning_conditioning_config=PlanningConditioningConfig(
            normalize_condition_tokens=normalize,
            condition_token_hidden_dim=hidden_dim,
            ego_history_duration_us=500_000,
        ),
        planning_config=PlanningConfig(normalize_bev_tokens=True),
    )
    return PlanningContextEncoder(input_bev_channels=64, config=config)


@pytest.mark.parametrize("normalize", [True, False])
def test_every_condition_encoder_ends_in_the_norm_or_in_none(normalize: bool) -> None:
    encoder = _context_encoder(normalize)
    last_layer = nn.LayerNorm if normalize else nn.Identity
    assert encoder.tp_encoder is not None
    for condition_encoder in (encoder.velocity_encoder, encoder.tp_encoder, encoder.ego_history_encoder):
        assert isinstance(condition_encoder[-1], last_layer)
    # The BEV tokens' norm is its own option.
    assert isinstance(encoder.bev_token_norm, nn.LayerNorm)


@pytest.mark.parametrize("normalize", [True, False])
def test_the_target_point_token_starts_at_zero_either_way(normalize: bool) -> None:
    tp_encoder = _context_encoder(normalize).tp_encoder
    assert tp_encoder is not None
    assert float(tp_encoder(torch.randn(8, 2)).detach().abs().max()) == 0.0


def test_without_the_norm_the_speed_token_keeps_its_size() -> None:
    torch.manual_seed(0)
    speeds = torch.tensor([[0.0], [1.0]])
    normalized = _context_encoder(True).velocity_encoder(speeds).norm(dim=-1)
    free = _context_encoder(False).velocity_encoder(speeds).norm(dim=-1)
    torch.testing.assert_close(normalized[0], normalized[1], rtol=1e-4, atol=0.0)
    assert abs(float((free[0] - free[1]).detach())) > 1e-3


def test_without_hidden_units_the_speed_and_target_point_tokens_are_linear() -> None:
    torch.manual_seed(0)
    encoder = _context_encoder(False, hidden_dim=None)
    assert encoder.tp_encoder is not None
    for condition_encoder in (encoder.velocity_encoder, encoder.tp_encoder):
        assert isinstance(condition_encoder[0], nn.Linear)
        assert isinstance(condition_encoder[1], nn.Identity)
    speeds = torch.tensor([[0.0], [0.5], [1.0]])
    tokens = encoder.velocity_encoder(speeds).detach()
    torch.testing.assert_close(tokens[1] - tokens[0], tokens[2] - tokens[1], rtol=1e-4, atol=1e-6)
    assert float(encoder.tp_encoder(torch.randn(8, 2)).detach().abs().max()) == 0.0


def test_linear_condition_tokens_refuse_the_norm() -> None:
    with pytest.raises(ValueError, match="normalize_condition_tokens"):
        _context_encoder(True, hidden_dim=None)


def test_the_bev_position_embedding_is_the_fixed_sine_on_the_planning_grid() -> None:
    encoder = _context_encoder(False)
    lidar_config = BevformerConfig(trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000)).lidar_config
    embedding = encoder.bev_position_embedding()
    assert embedding.shape[-2:] == (lidar_config.lidar_bev_grid_rows, lidar_config.lidar_bev_grid_cols)
    assert "bev_pos_embedding" not in dict(encoder.named_parameters())
    # Fixed: the same values for any tokens of that shape.
    torch.testing.assert_close(encoder.bev_position_embedding(torch.randn_like(embedding)), embedding)
