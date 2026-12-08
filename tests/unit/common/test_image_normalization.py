# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Image normalization by the encoder's own pretrained config."""

from __future__ import annotations

import pytest
import timm
import torch
from torch import nn

import timm_extensions as timm_extensions
from py123d_garage.common.image_normalization import ImageNormalization


def _imagenet_by_hand(image: torch.Tensor) -> torch.Tensor:
    normalized = image.clone()
    normalized[:, 0] = ((image[:, 0] / 255.0) - 0.485) / 0.229
    normalized[:, 1] = ((image[:, 1] / 255.0) - 0.456) / 0.224
    normalized[:, 2] = ((image[:, 2] / 255.0) - 0.406) / 0.225
    return normalized


@pytest.mark.parametrize("architecture", ["resnet34"])
def test_an_imagenet_encoder_gets_exactly_the_imagenet_normalization(architecture: str) -> None:
    encoder = timm.create_model(architecture, pretrained=False, features_only=True)
    image = torch.rand(2, 3, 8, 12, generator=torch.Generator().manual_seed(0)) * 255.0

    assert torch.equal(ImageNormalization(encoder)(image), _imagenet_by_hand(image))


@pytest.mark.parametrize(
    ("architecture", "mean", "std"),
    [
        ("vit_base_patch16_siglip_224.webli", 0.5, 0.5),
    ],
)
def test_an_encoder_gets_the_normalization_it_declares(architecture: str, mean: float, std: float) -> None:
    encoder = timm.create_model(architecture, pretrained=False, features_only=True, out_indices=(11,))
    image = torch.rand(1, 3, 8, 12, generator=torch.Generator().manual_seed(0)) * 255.0

    torch.testing.assert_close(ImageNormalization(encoder)(image), (image / 255.0 - mean) / std)


def test_an_encoder_without_a_declared_normalization_is_refused() -> None:
    with pytest.raises(ValueError, match="declares no input mean and std"):
        ImageNormalization(nn.Conv2d(3, 8, 3))


def test_the_normalization_adds_nothing_to_the_state_dict() -> None:
    encoder = timm.create_model("resnet34", pretrained=False, features_only=True)

    assert ImageNormalization(encoder).state_dict() == {}
