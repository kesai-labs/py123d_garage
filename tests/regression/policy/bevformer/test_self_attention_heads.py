# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The two BEV attentions' heads are their own settings, and an old config's num_heads replays to their defaults."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest
import torch
from omegaconf import OmegaConf

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.common.config_help.config_handling import replay_values
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.bevformer.bev_encoder import FusionLayer
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation

_ROW_HEIGHT = 64
_WIDTH = 128


def _policy(deformable_heads: int, self_attention_heads: int) -> BevformerPolicy:
    config = small_bevformer(
        BevformerConfig(
            trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
            required_target_point_distances_m=[45.0],
            camera_config=CameraConfig(
                image_width=_WIDTH,
                image_height=2 * _ROW_HEIGHT,
                past_camera_offset_us=500_000,
                num_past_camera_rows=1,
            ),
            bev_encoder_config=BevEncoderConfig(
                vision_encoder_pretrained=False,
                pre_norm_fusion_layers=True,
                qk_norm_fusion_layers=True,
                fusion_feedforward_activation="swiglu",
            ),
            lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
        ),
    )
    config = replace(
        config,
        bev_encoder_config=replace(
            config.bev_encoder_config,
            deformable_attention_num_heads=deformable_heads,
            self_attention_num_heads=self_attention_heads,
        ),
    )
    torch.manual_seed(0)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    return policy


@pytest.mark.parametrize(("deformable_heads", "self_attention_heads"), [(4, 4), (4, 2), (2, 4)])
def test_each_attention_takes_its_own_heads(deformable_heads: int, self_attention_heads: int) -> None:
    policy = _policy(deformable_heads, self_attention_heads)
    layer = cast(FusionLayer, policy.bev_encoder.fusion_layers[0])
    assert layer.self_attention_block.self_attention.num_heads == self_attention_heads
    assert layer.spatial_cross_attention.deformable_attention.num_heads == deformable_heads
    # The head size follows: the per-head query and key norms are over embed_dims / heads channels.
    embed_dims = layer.self_attention_block.self_attention.embed_dim
    assert layer.self_attention_block.q_norm.normalized_shape == (embed_dims // self_attention_heads,)
    policy.eval()
    frames = torch.randint(0, 256, (1, 3, 2 * _ROW_HEIGHT, _WIDTH), dtype=torch.uint8)
    with torch.no_grad():
        predictions = policy.forward(_features(frames, 2), _navigation())
    assert predictions.trajectory is not None
    assert torch.isfinite(predictions.trajectory).all()


def test_an_old_config_with_num_heads_replays_to_eight_heads_each() -> None:
    # Every BEVFormer run before the split saved num_heads: 8; replaying a checkpoint's config drops the unknown key.
    merged = OmegaConf.structured(BevEncoderConfig)
    replay_values(merged, {"num_heads": 8, "num_layers": 3}, skip_unknown=True)
    config = cast(BevEncoderConfig, OmegaConf.to_object(merged))
    assert config.deformable_attention_num_heads == 8
    assert config.self_attention_num_heads == 8
