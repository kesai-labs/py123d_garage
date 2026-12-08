# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The split dropout settings: their defaults build the old modules, and each setting reaches only its own module."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.base_bev.blocks.self_attention import SelfAttentionBlock
from py123d_garage.policy.base_bev.planning_decoder.flow_planning_decoder import (
    AdaptiveNormDecoderLayer,
    AdaptiveNormTransformerDecoder,
)
from py123d_garage.policy.bevformer.bev_encoder import FusionLayer
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.bevformer.small_config import small_bevformer


def _dropouts(layer: AdaptiveNormDecoderLayer) -> tuple[float, float, float, float, float, float]:
    return (
        layer.self_attn.dropout,
        layer.multihead_attn.dropout,
        layer.dropout1.p,
        layer.dropout2.p,
        layer.dropout3.p,
        layer.dropout.p,
    )


def test_the_defaults_build_the_old_layers() -> None:
    block = SelfAttentionBlock(64, 4, 128, 0.1, 0.2)
    assert block.self_attention.dropout == 0.1
    assert block.self_attention_dropout.p == 0.1
    assert block.feedforward_output_dropout.p == 0.2
    layer = cast(AdaptiveNormDecoderLayer, AdaptiveNormTransformerDecoder(64, 4, 2).layers[0])
    assert _dropouts(layer) == (0.1,) * 6
    # torch's default width, so the old checkpoints' SwiGLU shapes.
    assert layer.linear1.out_features == 2 * (2 * 2048 // 3)


def test_each_setting_reaches_only_its_module() -> None:
    block = SelfAttentionBlock(64, 4, 128, 0.1, 0.1, attention_weight_dropout=0.0)
    assert block.self_attention.dropout == 0.0
    assert block.self_attention_dropout.p == 0.1
    decoder = AdaptiveNormTransformerDecoder(
        64,
        4,
        2,
        feedforward_channels=384,
        attention_dropout=0.0,
        residual_dropout=0.2,
        feedforward_dropout=0.3,
    )
    for layer in cast(list[AdaptiveNormDecoderLayer], list(decoder.layers)):
        assert _dropouts(layer) == (0.0, 0.0, 0.2, 0.2, 0.2, 0.3)
        assert layer.linear1.out_features == 2 * (2 * 384 // 3)


def test_a_policy_passes_its_config_to_the_bev_encoder_and_the_planner() -> None:
    config = small_bevformer(
        BevformerConfig(
            trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
            required_target_point_distances_m=[45.0],
            camera_config=CameraConfig(image_width=128, image_height=128, past_camera_offset_us=500_000),
            bev_encoder_config=BevEncoderConfig(vision_encoder_pretrained=False, attention_weight_dropout=0.0),
            lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
        ),
    )
    config = replace(
        config,
        planning_config=replace(
            config.planning_config,
            feedforward_channels=384,
            attention_dropout=0.0,
            residual_dropout=0.05,
            feedforward_dropout=0.15,
        ),
    )
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    block = cast(FusionLayer, policy.bev_encoder.fusion_layers[0]).self_attention_block
    assert block.self_attention.dropout == 0.0
    assert block.self_attention_dropout.p == config.bev_encoder_config.attention_dropout
    layers = [module for module in policy.planning_decoder.modules() if isinstance(module, AdaptiveNormDecoderLayer)]
    assert layers
    for layer in layers:
        assert _dropouts(layer) == (0.0, 0.0, 0.05, 0.05, 0.05, 0.15)
        assert layer.linear1.out_features == 2 * (2 * 384 // 3)
