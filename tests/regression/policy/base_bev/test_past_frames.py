# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The past camera frames' supervision: per-frame encoder outputs, the BEV heads' frames and the label frames they score."""

from __future__ import annotations

import torch

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import (
    BevSemanticConfig,
    CameraConfig,
    CenterNetConfig,
    LidarConfig,
)
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.base_bev.base_bev_policy import (  # pyright: ignore[reportPrivateUsage]
    _frames_as_rows,
    _predicted_rows,
)
from py123d_garage.policy.base_bev.perception_decoder.bev_semantic_decoder import BevSemanticLabels
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation

_ROW_HEIGHT = 64
_WIDTH = 128


def _policy(supervise_past_frames: bool) -> BevformerPolicy:
    config = BevformerConfig(
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(
            image_width=_WIDTH,
            image_height=2 * _ROW_HEIGHT,
            past_camera_offset_us=500_000,
            num_past_camera_rows=1,
        ),
        bev_encoder_config=BevEncoderConfig(vision_encoder_pretrained=False),
        bev_semantic_config=BevSemanticConfig(supervise_past_frames=supervise_past_frames),
        box_detection_config=CenterNetConfig(supervise_past_frames=supervise_past_frames),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    return policy


def test_the_bev_heads_predict_every_frame_in_training_with_their_gates() -> None:
    frames = torch.randint(0, 256, (1, 3, 2 * _ROW_HEIGHT, _WIDTH), dtype=torch.uint8)
    policy = _policy(supervise_past_frames=True).train()
    encoding = policy.encode(_features(frames, 2))
    assert len(encoding.bev_frames) == 2
    assert len(encoding.image_frames) == 2
    predictions = policy.forward(_features(frames, 2), _navigation())
    assert predictions.bev_semantic is not None
    assert predictions.bev_semantic.shape[:2] == (1, 2)
    assert predictions.boxes is not None
    assert predictions.boxes.center_heatmap_logit_pred.shape[:2] == (1, 2)
    current = predictions.current_frame()
    assert current.bev_semantic is not None
    torch.testing.assert_close(current.bev_semantic, predictions.bev_semantic[:, -1])
    with torch.no_grad():
        evaluated = policy.eval().forward(_features(frames, 2), _navigation())
    assert evaluated.bev_semantic is not None
    assert evaluated.bev_semantic.shape[:2] == (1, 1)
    ungated = _policy(supervise_past_frames=False).train()
    assert len(ungated.encode(_features(frames, 2)).bev_frames) == 1
    ungated_semantic = ungated.forward(_features(frames, 2), _navigation()).bev_semantic
    assert ungated_semantic is not None
    assert ungated_semantic.shape[:2] == (1, 1)


def test_a_perspective_label_is_cut_to_the_rows_its_head_predicts() -> None:
    label = torch.arange(4 * 3).view(1, 4, 3)
    current_row = _predicted_rows(label, torch.zeros(1, 2, 3))
    canvas = _predicted_rows(label, torch.zeros(1, 4, 3))
    assert current_row is not None
    assert canvas is not None
    assert torch.equal(current_row, label[:, 2:])
    assert torch.equal(canvas, label)


def test_a_head_scores_the_last_frames_of_its_labels_as_batch_rows() -> None:
    """Labels of three frames against a prediction of the current frame alone, as in eval mode, or of all three."""
    labels = BevSemanticLabels(
        bev_semantic=torch.arange(2 * 3, dtype=torch.uint8).view(2, 3, 1, 1).expand(2, 3, 4, 4).contiguous(),
        bev_semantic_has_map=torch.ones(2, 3, dtype=torch.bool),
        bev_semantic_has_box_annotations=torch.ones(2, 3, dtype=torch.bool),
    )
    current = _frames_as_rows(labels, 1)
    every = _frames_as_rows(labels, 3)
    assert current is not None
    assert every is not None
    assert current.bev_semantic.shape == (2, 4, 4)
    # The current frame is the last: frame 2 of sample 0 (value 2) and of sample 1 (value 5).
    assert current.bev_semantic[:, 0, 0].tolist() == [2, 5]
    assert every.bev_semantic[:, 0, 0].tolist() == [0, 1, 2, 3, 4, 5]
