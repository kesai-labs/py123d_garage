# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""
The vision encoder's final norm on its feature levels: built for a ViT, refused for a CNN, filled into an older
checkpoint from the pretrained model.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
import torch
from timm.models import FeatureListNet
from timm.models._features import FeatureGetterNet
from torch import nn

from py123d_garage.policy.base_bev.blocks import vision_encoder as vision_encoder_module
from py123d_garage.policy.base_bev.blocks.vision_encoder import build_vision_encoder

_VIT = "vit_small_patch14_reg4_dinov2.lvd142m"
_KWARGS: dict[str, Any] = {"img_size": [56, 126]}


@pytest.mark.slow  # builds a full encoder
def test_the_norm_is_kept_and_applied_to_every_level() -> None:
    torch.manual_seed(0)
    normed = build_vision_encoder(_VIT, False, [5, 11], _KWARGS, True)
    assert isinstance(normed, FeatureGetterNet)
    assert normed.norm
    assert any(name.startswith("model.norm.") for name in normed.state_dict())
    plain = build_vision_encoder(_VIT, False, [5, 11], _KWARGS, False)
    assert not any(name.startswith("model.norm.") for name in plain.state_dict())
    plain.load_state_dict({name: tensor for name, tensor in normed.state_dict().items() if name in plain.state_dict()})
    image = torch.rand(1, 3, 56, 126)
    with torch.no_grad():
        normed_levels, plain_levels = normed(image), plain(image)
    norm = cast(nn.LayerNorm, cast(nn.Module, normed.model).norm)
    for normed_level, plain_level in zip(normed_levels, plain_levels, strict=True):
        tokens = plain_level.flatten(2).transpose(1, 2)
        expected = norm(tokens).transpose(1, 2).reshape(plain_level.shape)
        torch.testing.assert_close(normed_level, expected, atol=1e-5, rtol=1e-5)


def test_a_cnn_keeps_its_feature_hooks() -> None:
    assert isinstance(build_vision_encoder("resnet18", False, [3, 4], {}, True), FeatureListNet)


@pytest.mark.slow  # builds a full encoder
def test_a_checkpoint_without_the_norm_takes_it_from_the_pretrained_model(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    encoder = build_vision_encoder(_VIT, False, [11], _KWARGS, True)
    pretrained = build_vision_encoder(_VIT, False, [11], _KWARGS, True)
    pretrained_norm = cast(nn.LayerNorm, cast(nn.Module, cast(FeatureGetterNet, pretrained).model).norm)
    torch.nn.init.constant_(pretrained_norm.weight, 3.0)
    monkeypatch.setattr(vision_encoder_module, "build_vision_encoder", lambda *_args, **_kwargs: pretrained)
    older = {name: tensor for name, tensor in encoder.state_dict().items() if not name.startswith("model.norm.")}
    encoder.load_state_dict(older)
    norm = cast(nn.LayerNorm, cast(nn.Module, cast(FeatureGetterNet, encoder).model).norm)
    torch.testing.assert_close(norm.weight, torch.full_like(norm.weight, 3.0))
