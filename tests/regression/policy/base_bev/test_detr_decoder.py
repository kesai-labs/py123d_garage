# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The DETR box decoder on the image features: labels, loss, three seeds, every policy, and no effect on the driving."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from py123d.api import SceneAPI
from py123d.datatypes import DefaultBoxDetectionLabel

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.api.abstract_policy_tensors import AbstractFeatures, NavigationConditioning
from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig, CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.base_bev.camera_rotate_shift import BOX_LABEL_COLUMN, BOX_SPEED_COLUMN, NUM_BOX_COLUMNS
from py123d_garage.policy.base_bev.features import _camera_model_parameters
from py123d_garage.policy.base_bev.labels import BevLabels, _compute_center_net_labels
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from py123d_garage.training.concurrent_seeds_training import policy_forward_and_loss
from tests.regression.policy.bevformer import test_streaming_bevformer
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_bevformer_geometry import _NUPLAN_DISTORTION, _pinhole
from tests.regression.policy.transfuser import test_streaming_backbones

_ROW_HEIGHT = 64
_WIDTH = 128
_PATCH_ALIGNED_SIZE = [56, 126]
# (x, y, yaw, length, width) in the ego frame: two cars ahead of the camera and one beside the ego, outside its view.
_BOXES = np.array([[20.3, 1.2, 0.3, 4.5, 2.0], [28.0, -6.0, -2.0, 5.0, 2.1], [2.0, 20.0, 0.0, 4.4, 1.9]])
_SPEEDS = np.array([7.0, 0.0, 3.0])
_HEAD_PREFIX = "image_detr_"

# The smallest policy of each kind from its streaming test, with the features of one canvas.
_SMALL_POLICIES: dict[str, tuple[Callable[[], Any], Callable[[torch.Tensor], AbstractFeatures]]] = {
    "transfuser": (
        lambda: test_streaming_backbones._policy(
            f"{test_streaming_backbones._ENCODER}:StreamingBevEncoder",
            1,
        ),
        test_streaming_backbones._features,
    ),
    "bevformer": (
        lambda: test_streaming_bevformer._policy(1),
        lambda canvas: test_streaming_bevformer._features(canvas, 2),
    ),
}


def _with_detr(policy: Any, use_detr: bool, seed: int = 0) -> Any:
    """A fresh policy of the same kind and config, with box speeds and the image DETR decoder on or off."""
    config = cast(BevPolicyConfig, policy.policy_config)
    config = replace(
        config,
        box_detection_config=replace(config.box_detection_config, predict_box_velocity=True),
        image_detr_config=replace(config.image_detr_config, use_detr=use_detr),
    )
    name = type(policy).__name__.removesuffix("Policy").lower()
    torch.manual_seed(seed)
    fresh = type(policy)(PolicyConfig(**cast(dict[str, Any], {f"{name}_config": config})))
    fresh.initialize()
    return fresh


def _dinov2_bevformer(feature_indices: list[int], use_detr: bool, seed: int = 0) -> BevformerPolicy:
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
            vision_encoder_architecture="vit_small_patch14_reg4_dinov2.lvd142m",
            vision_encoder_pretrained=False,
            vision_encoder_feature_indices=feature_indices,
            vision_encoder_kwargs={"img_size": _PATCH_ALIGNED_SIZE},
            vision_encoder_input_size=_PATCH_ALIGNED_SIZE,
        ),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    return _with_detr(policy, use_detr, seed)


def _labels(policy: Any, batch_size: int = 1) -> BevLabels:
    """The policy's batched labels of the three boxes, read from cached tensors as from a store."""
    config = cast(BevPolicyConfig, policy.policy_config)
    center_net = _compute_center_net_labels(_BOXES, [DefaultBoxDetectionLabel.VEHICLE] * 3, _SPEEDS, config)
    camera_from_ego = torch.eye(4)
    camera_from_ego[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    assert config.planning_config.path_config is not None
    cached = {
        "trajectory": torch.rand(config.trajectory_num_steps, 3),
        "path": torch.rand(config.planning_config.path_config.num_points, 3),
        "action": torch.rand(config.trajectory_num_steps, 2),
        "bev_semantic": torch.zeros(config.lidar_config.bev_height_pixel, config.lidar_config.bev_width_pixel),
        "bev_semantic_has_map": torch.tensor(True),
        "camera_from_bev": camera_from_ego.expand(2, 1, 4, 4),
        "camera_model": camera_model.expand(2, 1, -1),
        "center_net_heatmap": center_net.center_net_heatmap,
        "center_net_wh": center_net.center_net_wh,
        "center_net_offset": center_net.center_net_offset,
        "center_net_yaw": center_net.center_net_yaw,
        "center_net_pixel_weight": center_net.center_net_pixel_weight,
        "center_net_avg_factor": center_net.center_net_avg_factor,
        "center_net_velocity": cast(torch.Tensor, center_net.center_net_velocity),
    }
    wide_config = cast(BevPolicyConfig | None, getattr(policy, "_wide_config", None))
    if wide_config is not None:
        # The wide store: both camera rows' BEV semantic rasters past the grid and the boxes as a list with their row,
        # here all in the current row.
        wide = wide_config.lidar_config
        agent_boxes = torch.zeros(len(_BOXES), 1 + NUM_BOX_COLUMNS)
        agent_boxes[:, 0] = 1
        agent_boxes[:, 1:6] = torch.as_tensor(_BOXES, dtype=torch.float32)
        agent_boxes[:, 1 + BOX_LABEL_COLUMN] = int(DefaultBoxDetectionLabel.VEHICLE)
        agent_boxes[:, 1 + BOX_SPEED_COLUMN] = torch.as_tensor(_SPEEDS, dtype=torch.float32)
        cached["bev_semantic_wide"] = torch.zeros(2 * wide.bev_height_pixel, wide.bev_width_pixel, dtype=torch.uint8)
        cached["agent_boxes"] = agent_boxes
    labels = cast(BevLabels, policy.build_labels(MagicMock(spec=SceneAPI), cached))
    return labels.apply(lambda tensor: tensor[None].expand(batch_size, *tensor.shape))


def _canvas(policy: Any) -> torch.Tensor:
    camera = cast(BevPolicyConfig, policy.policy_config).camera_config
    torch.manual_seed(1)
    return torch.randint(0, 256, (1, 3, camera.image_height, camera.image_width), dtype=torch.uint8)


def _navigation() -> NavigationConditioning:
    return NavigationConditioning(target_points=torch.zeros(1, 1, 2), target_point_headings=torch.zeros(1, 1))


def test_the_targets_are_the_stored_boxes_a_current_camera_sees() -> None:
    labels = _labels(_dinov2_bevformer([11], use_detr=True)).image_detr
    assert labels is not None
    num_classes = 4
    assert labels.detr_box_classes[0, 0].tolist() == [0, 0] + [num_classes] * 88
    expected = torch.tensor([[20.3, 1.2, 4.5, 2.0, 0.3, 7.0], [28.0, -6.0, 5.0, 2.1, -2.0, 0.0]])
    boxes = labels.detr_boxes[0, 0, :2]
    torch.testing.assert_close(boxes[:, [0, 1, 2, 3, 5]], expected[:, [0, 1, 2, 3, 5]], atol=1e-4, rtol=0)
    torch.testing.assert_close(torch.sin(boxes[:, 4]), torch.sin(expected[:, 4]), atol=1e-4, rtol=0)
    torch.testing.assert_close(torch.cos(boxes[:, 4]), torch.cos(expected[:, 4]), atol=1e-4, rtol=0)
    assert not labels.detr_boxes[0, 0, 2:].any()
    assert _labels(_dinov2_bevformer([11], use_detr=False)).image_detr is None


def test_the_decoder_reads_every_frame_and_view() -> None:
    policy = _dinov2_bevformer([11], use_detr=True).train()
    features = test_streaming_bevformer._features(_canvas(policy), 2)
    canvas = features.camera_feature.float().requires_grad_()
    frame_image_features = policy.bev_encoder(
        canvas,
        features.camera_from_bev,
        features.camera_model,
    ).frame_image_features
    assert frame_image_features is not None
    # Two frames of two views, each 4 x 9 patches of the ViT's 384 channels.
    assert frame_image_features.shape == (1, 2, 2, 384, 4, 9)
    context_tokens = policy.image_detr_context(frame_image_features, features.camera_from_bev, features.camera_model)
    assert context_tokens.shape == (1, 2 * 2 * 4 * 9, 384)
    # At their zero start the embeddings leave the tokens as the encoder made them, the frames oldest first.
    torch.testing.assert_close(context_tokens[0, :36], frame_image_features[0, 0, 0].flatten(1).T)
    torch.testing.assert_close(context_tokens[0, -36:], frame_image_features[0, 1, 1].flatten(1).T)
    predictions = policy.image_detr_decoder(context_tokens)
    labels = _labels(policy).image_detr
    assert labels is not None
    losses = policy.image_detr_decoder.compute_loss(predictions, labels)
    (losses["loss_detr_class"] + losses["loss_detr_box"]).backward()
    assert canvas.grad is not None
    past_row, current_row = canvas.grad[:, :, :_ROW_HEIGHT], canvas.grad[:, :, _ROW_HEIGHT:]
    for row in (past_row, current_row):
        for view in (row[..., : _WIDTH // 2], row[..., _WIDTH // 2 :]):
            assert view.abs().sum() > 0
    for embedding in (policy.image_detr_context.frame_embedding, policy.image_detr_context.view_embedding):
        assert embedding.grad is not None
        assert embedding.grad.abs().sum() > 0


@pytest.mark.parametrize("feature_indices", [[11], [2, 5, 8, 11]])
def test_the_loss_trains_the_vision_encoder_and_the_driving_is_unchanged(feature_indices: list[int]) -> None:
    policy = _dinov2_bevformer(feature_indices, use_detr=True).train()
    labels = _labels(policy)
    canvas = _canvas(policy)
    predictions = policy(test_streaming_bevformer._features(canvas, 2), _navigation())
    assert predictions.image_detr is not None
    # The polar position (cos and sin of the azimuth, log range), size, heading and speed.
    assert predictions.image_detr.detr_boxes.shape == (1, 1, 90, 8)
    assert labels.image_detr is not None
    losses = policy.image_detr_decoder.compute_loss(predictions.image_detr, labels.image_detr)
    assert set(losses) == {
        "loss_detr_class",
        "loss_detr_box",
        "loss_detr_denoising_class",
        "loss_detr_denoising_box",
    }
    weights = policy.loss_weights(0)
    assert set(losses) <= set(weights)
    assert sum(weights.values()) == pytest.approx(1.0)
    total = sum(losses.values(), torch.zeros(()))
    assert torch.isfinite(total)
    total.backward()
    gradients = {name: parameter.grad for name, parameter in policy.named_parameters()}
    assert all(gradient is None or torch.isfinite(gradient).all() for gradient in gradients.values())
    for prefix in ("bev_encoder.vision_encoder", _HEAD_PREFIX):
        assert any(
            gradient is not None and gradient.abs().sum() > 0
            for name, gradient in gradients.items()
            if name.startswith(prefix)
        ), prefix
    # Nothing but the image encoder feeds the decoder, so the BEV and the planner get no gradient from it.
    assert all(
        gradient is None
        for name, gradient in gradients.items()
        if name.startswith(("bev_encoder.fusion_layers", "bev_encoder.downsampling", "planning_decoder"))
    )
    # A sample without box annotations adds no loss.
    unannotated = replace(labels.image_detr, detr_has_box_annotations=torch.tensor([False]))
    unannotated_losses = policy.image_detr_decoder.compute_loss(predictions.image_detr, unannotated)
    assert all(loss == 0 for loss in unannotated_losses.values())

    without_decoder = _dinov2_bevformer(feature_indices, use_detr=False)
    state = policy.state_dict()
    without_decoder.load_state_dict({key: tensor for key, tensor in state.items() if not key.startswith(_HEAD_PREFIX)})
    policy.eval()
    without_decoder.eval()
    with torch.no_grad():
        with_decoder_predictions = policy(test_streaming_bevformer._features(canvas, 2), _navigation())
        without_decoder_predictions = without_decoder(test_streaming_bevformer._features(canvas, 2), _navigation())
    assert with_decoder_predictions.image_detr is None
    assert with_decoder_predictions.trajectory is not None
    assert without_decoder_predictions.trajectory is not None
    assert torch.equal(with_decoder_predictions.trajectory, without_decoder_predictions.trajectory)


@pytest.mark.parametrize("name", list(_SMALL_POLICIES))
def test_every_policy_builds_and_trains_the_decoder(name: str) -> None:
    build_policy, build_features = _SMALL_POLICIES[name]
    without_decoder = _with_detr(build_policy(), use_detr=False)
    policy = _with_detr(without_decoder, use_detr=True).train()
    # The option adds the decoder's parameters and nothing else, and reads the same stores.
    assert not any(key.startswith(_HEAD_PREFIX) for key in without_decoder.state_dict())
    decoder_keys = set(policy.state_dict()) ^ set(without_decoder.state_dict())
    assert decoder_keys
    assert all(key.startswith(_HEAD_PREFIX) for key in decoder_keys)
    signatures = [
        {name: spec.signature for name, spec in built._permanent_cache_specs().items()}
        for built in (policy, without_decoder)
    ]
    assert signatures[0] == signatures[1]

    optimizer = torch.optim.SGD(policy.parameters(), lr=1e-3)
    total_loss, losses, predictions = policy_forward_and_loss(
        policy,
        build_features(_canvas(policy)),
        _labels(policy),
        _navigation(),
        policy.loss_weights(0),
        channels_last=True,
    )
    assert cast(Any, predictions).image_detr is not None
    assert {"loss_detr_class", "loss_detr_box"} <= set(losses)
    assert torch.isfinite(total_loss)
    total_loss.backward()
    decoder_gradients = [parameter.grad for key, parameter in policy.named_parameters() if key.startswith(_HEAD_PREFIX)]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in decoder_gradients)
    assert any(gradient.abs().sum() > 0 for gradient in decoder_gradients)
    optimizer.step()
    assert all(torch.isfinite(parameter).all() for parameter in policy.parameters())


def test_the_feed_forward_width_is_a_setting_with_the_old_width_as_default() -> None:
    base = test_streaming_bevformer._policy(1)
    default = _with_detr(base, True)
    width = cast(BevPolicyConfig, default.policy_config).image_detr_config.embed_dims
    # None is 2 x embed_dims, the width before it was a setting, so the SwiGLU keeps its shapes.
    assert default.image_detr_decoder.layers[0].linear1.out_features == 2 * (2 * 2 * width // 3)
    config = cast(BevformerConfig, base.policy_config)
    config = replace(config, image_detr_config=replace(config.image_detr_config, feedforward_channels=96))
    wider = _with_detr(type(base)(PolicyConfig(bevformer_config=config)), True)
    assert all(layer.linear1.out_features == 2 * (2 * 96 // 3) for layer in wider.image_detr_decoder.layers)
