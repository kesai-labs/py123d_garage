# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The hand-written encoders through timm's features_only."""

from __future__ import annotations

from typing import Any

import pytest
import timm
import torch

import timm_extensions as timm_extensions


@pytest.mark.parametrize(
    ("architecture", "channels", "kwargs"),
    [
        ("moge_v2_vit_base_patch14", 768, {}),
        ("moge_v3_vit_large_patch14", 1024, {"depth": 12}),
        ("moge_v3_vit_giant_patch14", 1536, {"depth": 12}),
    ],
)
def test_a_patch14_encoder_returns_trainable_maps_of_the_chosen_blocks(
    architecture: str,
    channels: int,
    kwargs: dict[str, Any],
) -> None:
    encoder = timm.create_model(
        architecture,
        pretrained=False,
        features_only=True,
        out_indices=(5, 11),
        img_size=(56, 84),
        **kwargs,
    )
    image = torch.randn(2, 3, 56, 84)

    feature_maps = encoder(image)

    assert [tuple(feature_map.shape) for feature_map in feature_maps] == [(2, channels, 4, 6)] * 2
    torch.stack([feature_map.square().mean() for feature_map in feature_maps]).sum().backward()
    assert all(parameter.grad is not None for parameter in encoder.parameters() if parameter.requires_grad)
