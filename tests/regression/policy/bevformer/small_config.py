# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""A small BEVFormer for tests: the default vision encoder, the other widths and depths cut, 4 m BEV cells."""

from __future__ import annotations

from dataclasses import replace

from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig


def small_bevformer(config: BevformerConfig) -> BevformerConfig:
    """
    The config with every module the tests run but at a fraction of the cost: one fusion layer, 64 wide.

    Args:
        config: the config of the test.

    Returns:
        the config at test size.
    """
    return replace(
        config,
        bev_encoder_config=replace(
            config.bev_encoder_config,
            embed_dims=64,
            num_layers=1,
            deformable_attention_num_heads=4,
            self_attention_num_heads=4,
            feedforward_channels=128,
            bev_cell_size_m=4.0,
            bev_channels=64,
        ),
        planning_config=replace(
            config.planning_config,
            num_bev_cross_attention_layers=2,
            num_bev_cross_attention_heads=4,
            token_dim=64,
        ),
        image_detr_config=replace(config.image_detr_config, embed_dims=64, num_heads=4, num_decoder_layers=1),
    )
