# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Streaming a rollout frame by frame must match the canvas forward pass the model trains on."""

from __future__ import annotations

import pytest
import torch
from py123d.geometry import PoseSE2Index

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.config.schema.policy.base_bev_config import BevSemanticConfig, CameraConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import BevEncoderConfig, TransfuserConfig
from py123d_garage.policy.base_bev.features import BevCameraGeometryFeatures
from py123d_garage.policy.transfuser.bev_encoder import (
    FrameTokens,
    StreamingBevEncoder,
)
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from tests.unit.policy.base_bev.camera_geometry import camera_geometry

_ENCODER = "py123d_garage.policy.transfuser.bev_encoder"


def _policy_config(
    num_past_camera_rows: int,
    bev_encoder_target: str = _ENCODER + ":BevEncoder",
    bev_per_frame: bool = False,
) -> TransfuserConfig:
    return TransfuserConfig(
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(
            image_width=256,
            image_height=128 * (1 + num_past_camera_rows),
            past_camera_offset_us=500_000,
            num_past_camera_rows=num_past_camera_rows,
        ),
        bev_encoder_config=BevEncoderConfig(
            vision_encoder_pretrained=False,
            latent=True,
            bev_encoder_target=bev_encoder_target,
            bev_per_frame=bev_per_frame,
        ),
        bev_semantic_config=BevSemanticConfig(supervise_past_frames=bev_per_frame),
    )


def _policy(bev_encoder_target: str, num_past_camera_rows: int, bev_per_frame: bool = False) -> TransfuserPolicy:
    config = _policy_config(num_past_camera_rows, bev_encoder_target, bev_per_frame)
    torch.manual_seed(0)
    policy = TransfuserPolicy(PolicyConfig(transfuser_config=config))
    policy.initialize()
    return policy.eval()


def _features(camera_feature: torch.Tensor, policy: TransfuserPolicy | None = None) -> BevCameraGeometryFeatures:
    """The features of a canvas; the camera geometry covers the policy's rows, or the canvas' rows of 128 pixels."""
    if policy is not None:
        camera_from_bev, camera_model = camera_geometry(policy.policy_config)
    else:
        camera_from_bev, camera_model = camera_geometry(_policy_config(camera_feature.shape[-2] // 128 - 1))
    return BevCameraGeometryFeatures(
        camera_from_bev=camera_from_bev,
        camera_model=camera_model,
        camera_feature=camera_feature,
        velocity=torch.zeros(1, 1),
        velocity_vector=torch.zeros(1, 2),
        acceleration_vector=torch.zeros(1, 2),
        ego_history=None,
        lidar_feature=None,
    )


def _navigation() -> NavigationConditioning:
    return NavigationConditioning(
        target_points=torch.zeros(1, 1, 2),
        target_point_headings=torch.zeros(1, 1),
    )


@pytest.mark.parametrize("bev_per_frame", [False, True])
@pytest.mark.parametrize("num_past_camera_rows", [1, 2])
def test_streaming_matches_the_canvas(num_past_camera_rows: int, bev_per_frame: bool) -> None:
    policy = _policy(f"{_ENCODER}:StreamingBevEncoder", num_past_camera_rows, bev_per_frame)
    frames = [torch.randint(0, 256, (1, 3, 128, 256), dtype=torch.uint8) for _ in range(4)]
    past_frame_tokens: list[FrameTokens] = []
    with torch.no_grad():
        for step, frame in enumerate(frames):
            # The canvas repeats the oldest frame a rollout has, oldest row on top.
            rows = [frames[max(step - offset, 0)] for offset in reversed(range(1 + num_past_camera_rows))]
            canvas_predictions = policy.forward(_features(torch.cat(rows, dim=2), policy), _navigation())
            streamed_predictions, frame_tokens = policy.forward_streaming(
                _features(frame, policy),
                _navigation(),
                past_frame_tokens,
            )
            past_frame_tokens = [frame_tokens, *past_frame_tokens][:num_past_camera_rows]
            assert canvas_predictions.trajectory is not None
            assert streamed_predictions.trajectory is not None
            torch.testing.assert_close(
                streamed_predictions.trajectory[..., : len(PoseSE2Index)],
                canvas_predictions.trajectory[..., : len(PoseSE2Index)],
                atol=1e-4,
                rtol=1e-4,
            )


def test_streaming_image_tokens_ignore_the_past() -> None:
    policy = _policy(f"{_ENCODER}:StreamingBevEncoder", 1)
    bev_encoder = policy.bev_encoder
    assert isinstance(bev_encoder, StreamingBevEncoder)
    frame = torch.rand(1, 3, 128, 256) * 255
    camera_from_bev, camera_model = camera_geometry(policy.policy_config)
    with torch.no_grad():
        alone = bev_encoder.stream(frame, [], None, camera_from_bev, camera_model)[1]
        earlier = bev_encoder.stream(torch.rand_like(frame) * 255, [], None, camera_from_bev, camera_model)[1]
        after_past = bev_encoder.stream(frame, [earlier], None, camera_from_bev, camera_model)[1]
    for alone_tokens, after_past_tokens in zip(alone, after_past, strict=True):
        torch.testing.assert_close(alone_tokens, after_past_tokens)


def test_one_bev_per_frame_in_training_with_the_past_gate() -> None:
    """Every frame's own BEV reaches the BEV semantic head in training; eval decodes the current frame's alone."""
    policy = _policy(f"{_ENCODER}:StreamingBevEncoder", 1, bev_per_frame=True).train()
    canvas = torch.randint(0, 256, (1, 3, 256, 256), dtype=torch.uint8)
    encoding = policy.encode(_features(canvas, policy))
    assert len(encoding.bev_frames) == 2
    # The frames' BEVs differ: each read its own frame's image tokens.
    assert not torch.allclose(encoding.bev_frames[0], encoding.bev_frames[1])
    predictions = policy.forward(_features(canvas, policy), _navigation())
    assert predictions.bev_semantic is not None
    assert predictions.bev_semantic.shape[:2] == (1, 2)
    predictions.bev_semantic.float().square().mean().backward()
    bev_encoder = policy.bev_encoder
    assert isinstance(bev_encoder, StreamingBevEncoder)
    assert bev_encoder.frame_bev_embedding is not None
    gradient = bev_encoder.frame_bev_embedding[0].grad
    assert gradient is not None
    assert torch.isfinite(gradient).all()


def test_the_canvas_encoder_refuses_one_bev_per_frame() -> None:
    with pytest.raises(ValueError, match="StreamingBevEncoder"):
        _policy(f"{_ENCODER}:BevEncoder", 1, bev_per_frame=True)
