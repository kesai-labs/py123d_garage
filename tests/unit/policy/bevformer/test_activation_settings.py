# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The activation and down-sampler norm settings build the layers they name, and the defaults keep SiLU and LayerNorm."""

from __future__ import annotations

import pytest
from timm.layers.norm import LayerNorm2d
from torch import nn

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.common.config_help.import_string import import_class
from py123d_garage.config.schema.policy.base_bev_config import DetrConfig, PlanningConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy


def _policy(activation: str = "torch.nn:SiLU", norm: str = "timm.layers.norm:LayerNorm2d") -> BevformerPolicy:
    config = BevformerConfig(
        image_detr_config=DetrConfig(use_detr=False),
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        bev_encoder_config=BevEncoderConfig(
            vision_encoder_pretrained=False,
            activation=activation,
            downsampler_norm=norm,
        ),
        planning_config=PlanningConfig(activation=activation),
        head_activation=activation,
    )
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.build_model(from_local_checkpoint=False)
    return policy


def _types(module: nn.Module) -> set[type[nn.Module]]:
    return {type(child) for child in module.modules()}


def test_defaults_keep_silu_and_layer_norm() -> None:
    policy = _policy()
    encoder = policy.bev_encoder
    assert nn.SiLU in _types(encoder.downsampling)
    assert LayerNorm2d in _types(encoder.downsampling)
    assert nn.BatchNorm2d not in _types(policy)
    assert nn.ReLU not in _types(policy)


def test_relu_and_batch_norm() -> None:
    default = _policy()
    policy = _policy("torch.nn:ReLU", "torch.nn:BatchNorm2d")
    encoder = policy.bev_encoder
    assert nn.ReLU in _types(encoder.downsampling)
    assert nn.BatchNorm2d in _types(encoder.downsampling)
    assert LayerNorm2d not in _types(encoder.downsampling)
    assert encoder.top_down is not None
    assert isinstance(encoder.top_down.activation, nn.ReLU)
    assert nn.ReLU in _types(policy.center_net_decoder)
    # Only the down-sampler's norms change; SwiGLU and the flow decoder's modulation have no activation module.
    assert nn.SiLU not in _types(encoder.downsampling) | _types(policy.center_net_decoder)
    default_keys = set(default.state_dict())
    keys = set(policy.state_dict())
    assert {
        key for key in keys - default_keys if not key.endswith(("running_mean", "running_var", "num_batches_tracked"))
    } == set()
    assert default_keys - keys == set()


def test_import_class_rejects_other_types() -> None:
    with pytest.raises(TypeError):
        import_class("torch.nn.functional:relu", nn.Module)
    with pytest.raises(TypeError):
        import_class("torch:Tensor", nn.Module)
