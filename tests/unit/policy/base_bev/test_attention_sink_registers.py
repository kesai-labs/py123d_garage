# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The attention sinks join the BEV encoder's self-attention, and only the fusion registers leave the encoder."""

from __future__ import annotations

import pytest
import torch

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.policy.transfuser.bev_encoder import GPT


def _gpt(num_registers: int, num_attention_sinks: int) -> GPT:
    config = TransfuserConfig(
        trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000),
        required_target_point_distances_m=[45.0],
    )
    torch.manual_seed(0)
    return GPT(64, 4, 1, config, num_registers=num_registers, num_attention_sinks=num_attention_sinks).eval()


@pytest.mark.parametrize(("num_registers", "num_attention_sinks"), [(4, 0), (4, 4), (0, 4), (0, 0)])
def test_only_the_fusion_registers_leave_the_fusion(num_registers: int, num_attention_sinks: int) -> None:
    gpt = _gpt(num_registers, num_attention_sinks)
    total = num_registers + num_attention_sinks
    assert (gpt.registers is None) == (total == 0)
    if gpt.registers is not None:
        assert gpt.registers.shape == (1, total, 64)
    image, lidar = torch.randn(2, 64, 4, 6), torch.randn(2, 64, 8, 8)
    position_embedding = torch.zeros(1, 4 * 6 + 8 * 8, 64)
    with torch.no_grad():
        image_out, lidar_out, registers = gpt(image, lidar, position_embedding=position_embedding)
    assert image_out.shape == image.shape
    assert lidar_out.shape == lidar.shape
    if num_registers:
        assert registers is not None
        assert registers.shape == (2, num_registers, 64)
    else:
        assert registers is None


def test_the_sinks_take_part_in_the_attention() -> None:
    """The same weights with other sink values give other outputs: the sinks are in the stream, not beside it."""
    gpt = _gpt(4, 4)
    image, lidar = torch.randn(2, 64, 4, 6), torch.randn(2, 64, 8, 8)
    position_embedding = torch.zeros(1, 4 * 6 + 8 * 8, 64)
    with torch.no_grad():
        before = gpt(image, lidar, position_embedding=position_embedding)[1]
        assert gpt.registers is not None
        gpt.registers[:, 4:] += 5.0
        after = gpt(image, lidar, position_embedding=position_embedding)[1]
    assert not torch.allclose(before, after)
