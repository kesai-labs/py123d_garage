# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""BEVFormer's pre-norm fusion layers and LayerNorm down-sampling: they drive, stream and train."""

from __future__ import annotations

from typing import cast

import pytest
import torch
from timm.layers.norm import LayerNorm2d
from torch import nn

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.bevformer.bev_encoder import FusionLayer
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation

_ROW_HEIGHT = 64
_WIDTH = 128


def _policy(**bev_encoder: object) -> BevformerPolicy:
    config = BevformerConfig(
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
            **bev_encoder,  # pyright: ignore[reportArgumentType]
        ),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    return policy


@pytest.mark.parametrize("registers", [0, 4])
def test_the_layers_drive_stream_and_train(registers: int) -> None:
    policy = _policy(num_fusion_registers=registers)
    block = cast(FusionLayer, policy.bev_encoder.fusion_layers[0]).self_attention_block
    swiglu = sum(p.numel() for module in (block.feedforward_in, block.feedforward_out) for p in module.parameters())
    encoder_config = small_bevformer(BevformerConfig()).bev_encoder_config
    width, hidden = encoder_config.embed_dims, encoder_config.feedforward_channels
    # SwiGLU keeps the parameter budget of the ReLU network it replaces.
    relu = 2 * width * hidden + hidden + width
    assert abs(swiglu - relu) / relu < 0.01, (swiglu, relu)
    # LayerNorm2d is the planning-grid blocks' default norm (bev_encoder_config.downsampler_norm).
    assert any(isinstance(module, LayerNorm2d) for module in policy.bev_encoder.downsampling.modules())
    assert not any(isinstance(module, nn.BatchNorm2d) for module in policy.bev_encoder.downsampling.modules())

    policy.eval()
    frames = [torch.randint(0, 256, (1, 3, _ROW_HEIGHT, _WIDTH), dtype=torch.uint8) for _ in range(2)]
    with torch.no_grad():
        canvas = policy.forward(_features(torch.cat(frames, dim=2), 2), _navigation())
        _, current_features = policy.forward_streaming(_features(frames[0], 2), _navigation(), [])
        streamed, _ = policy.forward_streaming(_features(frames[1], 2), _navigation(), [current_features])
    assert canvas.trajectory is not None
    assert streamed.trajectory is not None
    assert torch.isfinite(canvas.trajectory).all()
    torch.testing.assert_close(streamed.trajectory, canvas.trajectory, atol=1e-4, rtol=1e-4)

    policy.train()
    batch = torch.cat([torch.cat(frames, dim=2)] * 2)
    features = _features(batch[:1], 2)
    predictions = policy.forward(features, _navigation())
    trained = [
        tensor for tensor in vars(predictions).values() if isinstance(tensor, torch.Tensor) and tensor.requires_grad
    ]
    torch.stack([tensor.float().square().mean() for tensor in trained]).sum().backward()
    for parameter in [block.q_norm.weight, block.feedforward_in.weight, *policy.bev_encoder.downsampling.parameters()]:
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
