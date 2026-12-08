# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Streaming a rollout frame by frame must match the canvas forward pass the BEVFormer model trains on."""

from __future__ import annotations

import pytest
import torch
from py123d.geometry import PoseSE2Index

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.base_bev.features import BevCameraGeometryFeatures, _camera_model_parameters
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_bevformer_geometry import _NUPLAN_DISTORTION, _pinhole

_ROW_HEIGHT = 64
_WIDTH = 128
_NUM_VIEWS = 2


def _policy(num_past_camera_rows: int) -> BevformerPolicy:
    config = BevformerConfig(
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(
            image_width=_WIDTH,
            image_height=_ROW_HEIGHT * (1 + num_past_camera_rows),
            past_camera_offset_us=500_000,
            num_past_camera_rows=num_past_camera_rows,
        ),
        bev_encoder_config=BevEncoderConfig(
            vision_encoder_pretrained=False,
        ),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    return policy.eval()


def _features(camera_feature: torch.Tensor, num_frames: int) -> BevCameraGeometryFeatures:
    camera_from_ego = torch.eye(4)
    camera_from_ego[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    return BevCameraGeometryFeatures(
        camera_feature=camera_feature,
        velocity=torch.zeros(1, 1),
        camera_from_bev=camera_from_ego.expand(1, num_frames, _NUM_VIEWS, 4, 4).contiguous(),
        camera_model=camera_model.expand(1, num_frames, _NUM_VIEWS, -1).contiguous(),
    )


def _navigation() -> NavigationConditioning:
    return NavigationConditioning(
        target_points=torch.zeros(1, 1, 2),
        target_point_headings=torch.zeros(1, 1),
    )


@pytest.mark.parametrize("num_past_camera_rows", [1, 2])
def test_streaming_matches_the_canvas(num_past_camera_rows: int) -> None:
    policy = _policy(num_past_camera_rows)
    num_frames = 1 + num_past_camera_rows
    frames = [torch.randint(0, 256, (1, 3, _ROW_HEIGHT, _WIDTH), dtype=torch.uint8) for _ in range(4)]
    past_frame_features: list[torch.Tensor] = []
    with torch.no_grad():
        for step, frame in enumerate(frames):
            # The canvas repeats the oldest frame a rollout has, oldest row on top.
            rows = [frames[max(step - offset, 0)] for offset in reversed(range(num_frames))]
            canvas_predictions = policy.forward(_features(torch.cat(rows, dim=2), num_frames), _navigation())
            streamed_predictions, frame_features = policy.forward_streaming(
                _features(frame, num_frames),
                _navigation(),
                past_frame_features,
            )
            past_frame_features = [frame_features, *past_frame_features][:num_past_camera_rows]
            assert canvas_predictions.trajectory is not None
            assert streamed_predictions.trajectory is not None
            torch.testing.assert_close(
                streamed_predictions.trajectory[..., : len(PoseSE2Index)],
                canvas_predictions.trajectory[..., : len(PoseSE2Index)],
                atol=1e-4,
                rtol=1e-4,
            )


def test_streaming_image_features_ignore_the_past() -> None:
    policy = _policy(1)
    bev_encoder = policy.bev_encoder
    frame = torch.rand(1, 3, _ROW_HEIGHT, _WIDTH) * 255
    features = _features(frame.to(torch.uint8), 2)
    with torch.no_grad():
        alone = bev_encoder.stream(frame, [], features.camera_from_bev, features.camera_model)[1]
        earlier = bev_encoder.stream(torch.rand_like(frame) * 255, [], features.camera_from_bev, features.camera_model)[
            1
        ]
        after_past = bev_encoder.stream(frame, [earlier], features.camera_from_bev, features.camera_model)[1]
    torch.testing.assert_close(alone, after_past)
