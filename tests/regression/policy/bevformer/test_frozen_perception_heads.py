# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Frozen perception heads keep their weights, run at inference and skip training, from the first step or from a later epoch; so does a BEV encoder frozen during the training."""

from __future__ import annotations

import torch

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation

_ROW_HEIGHT = 64
_WIDTH = 128


def _policy(
    freeze_perception_heads_after_epochs: int | None,
    freeze_bev_encoder_after_epochs: int | None = None,
) -> BevformerPolicy:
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
            freeze_bev_encoder_after_epochs=freeze_bev_encoder_after_epochs,
        ),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
        freeze_perception_heads_after_epochs=freeze_perception_heads_after_epochs,
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    return policy


def test_frozen_heads_keep_their_weights_and_run_only_at_inference() -> None:
    policy = _policy(freeze_perception_heads_after_epochs=0)
    assert any(name.startswith("center_net_decoder.") for name in policy.state_dict())
    for module in (policy.center_net_decoder, policy.bev_semantic_decoder, policy.bev_encoder.top_down):
        assert module is not None
        assert not any(parameter.requires_grad for parameter in module.parameters())
    weights = policy.loss_weights(0)
    assert all(weight == 0.0 for name, weight in weights.items() if name.startswith(("loss_center_net", "loss_bev")))
    assert weights["loss_trajectory"] > 0.0

    canvas = torch.randint(0, 256, (1, 3, 2 * _ROW_HEIGHT, _WIDTH), dtype=torch.uint8)
    policy.train()
    assert not policy.center_net_decoder.training
    trained = policy.forward(_features(canvas, 2), _navigation())
    assert trained.boxes is None
    assert trained.bev_semantic is None
    assert trained.trajectory is not None
    trained.trajectory.float().square().mean().backward()

    policy.eval()
    with torch.no_grad():
        evaluated = policy.forward(_features(canvas, 2), _navigation())
    assert evaluated.boxes is not None
    assert evaluated.bev_semantic is not None


def _trainable(module: torch.nn.Module | None) -> bool:
    assert module is not None
    return all(parameter.requires_grad for parameter in module.parameters())


def _frozen(module: torch.nn.Module | None) -> bool:
    assert module is not None
    return not any(parameter.requires_grad for parameter in module.parameters()) and not any(
        submodule.training for submodule in module.modules()
    )


def test_the_heads_and_the_encoder_freeze_at_their_own_epochs() -> None:
    """Heads after 2 epochs, the BEV encoder after 3: each trains until its epoch and is frozen from it on."""
    policy = _policy(freeze_perception_heads_after_epochs=2, freeze_bev_encoder_after_epochs=3)
    policy.train()
    canvas = torch.randint(0, 256, (1, 3, 2 * _ROW_HEIGHT, _WIDTH), dtype=torch.uint8)

    for epoch in (0, 1):
        policy.on_train_epoch_start(epoch)
        assert _trainable(policy.center_net_decoder)
        assert _trainable(policy.bev_encoder)
        assert policy.center_net_decoder.training
        assert policy.loss_weights(epoch)["loss_center_net_heatmap"] > 0.0
    assert policy.forward(_features(canvas, 2), _navigation()).boxes is not None

    policy.on_train_epoch_start(2)
    assert _frozen(policy.center_net_decoder)
    assert _frozen(policy.bev_encoder.top_down)
    assert policy.bev_encoder.vision_encoder.training
    assert all(parameter.requires_grad for parameter in policy.bev_encoder.vision_encoder.parameters())
    assert policy.loss_weights(2)["loss_center_net_heatmap"] == 0.0
    assert policy.loss_weights(2)["loss_trajectory"] > policy.loss_weights(1)["loss_trajectory"]
    trained = policy.forward(_features(canvas, 2), _navigation())
    assert trained.boxes is None
    assert trained.trajectory is not None

    policy.on_train_epoch_start(3)
    assert _frozen(policy.bev_encoder)
    assert _trainable(policy.planning_decoder)
    assert policy.planning_decoder.training
    # A callback's eval() and train() round trip keeps the frozen parts in eval mode.
    policy.eval()
    policy.train()
    assert _frozen(policy.bev_encoder)
    assert _frozen(policy.center_net_decoder)
    assert policy.planning_decoder.training
    trained = policy.forward(_features(canvas, 2), _navigation())
    assert trained.trajectory is not None
    trained.trajectory.float().square().mean().backward()
    assert all(parameter.grad is None for parameter in policy.bev_encoder.parameters())


def test_a_training_resumed_past_the_freeze_epoch_starts_frozen() -> None:
    """The model is built trainable, so the optimizer holds every parameter; the first epoch hook then freezes."""
    policy = _policy(freeze_perception_heads_after_epochs=2, freeze_bev_encoder_after_epochs=2)
    policy.train()
    assert _trainable(policy.bev_encoder)
    policy.on_train_epoch_start(7)
    assert _frozen(policy.bev_encoder)
    assert _frozen(policy.center_net_decoder)
    assert policy.loss_weights(7)["loss_center_net_heatmap"] == 0.0
