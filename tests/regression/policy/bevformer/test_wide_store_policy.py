# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""BEVFormer on its one store: without a planner, with the DETR head, and in a moved frame."""

from __future__ import annotations

from dataclasses import replace
from typing import cast
from unittest.mock import MagicMock

import pytest
import torch
from py123d.api import SceneAPI
from py123d.datatypes import DefaultBoxDetectionLabel

from py123d_garage.config.schema.policy.base_bev_config import ActionConfig, DetrConfig, DetrFrames
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.base_bev.camera_rotate_shift import (
    BOX_TRACK_COLUMN,
    NUM_BOX_COLUMNS,
    RotateShiftLabels,
    camera_row_boxes,
    moved_boxes,
)
from py123d_garage.policy.base_bev.features import _camera_model_parameters
from py123d_garage.policy.base_bev.labels import build_image_detr_labels
from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import CenterNetLabels
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.base_bev.test_detr_decoder import _BOXES, _SPEEDS, _dinov2_bevformer
from tests.regression.policy.bevformer.test_bevformer_geometry import _NUPLAN_DISTORTION, _pinhole

# The camera rows of the DETR test's canvas, the past one and the current one; the stored boxes carry their row.
_CURRENT_ROW = 1


def _config(use_detr: bool, planner: bool = False) -> BevformerConfig:
    """The DETR test's small DINOv2 BEVFormer, by default without the planner, as a pretrain or the store build runs it."""
    config = cast(BevformerConfig, _dinov2_bevformer([11], use_detr=False).policy_config)
    return replace(
        config,
        planning_config=replace(
            config.planning_config,
            use_planning_decoder=planner,
            unicycle_action_config=ActionConfig() if planner else config.planning_config.unicycle_action_config,
        ),
        box_detection_config=replace(config.box_detection_config, predict_box_velocity=True),
        image_detr_config=DetrConfig(use_detr=use_detr),
    )


def _cached(policy: BevformerPolicy) -> dict[str, torch.Tensor]:
    """
    The wide store's tensors of the DETR test's three boxes in the current camera row, with its camera, which sees the
    first two; the past row has no boxes and an empty raster.
    """
    boxes = torch.zeros(len(_BOXES), 1 + NUM_BOX_COLUMNS)
    boxes[:, 0] = _CURRENT_ROW
    boxes[:, 1:6] = torch.as_tensor(_BOXES, dtype=torch.float32)
    boxes[:, 6] = int(DefaultBoxDetectionLabel.VEHICLE)
    boxes[:, 7] = torch.as_tensor(_SPEEDS, dtype=torch.float32)
    wide = policy._wide_config.lidar_config  # pyright: ignore[reportPrivateUsage]
    camera_from_ego = torch.eye(4)
    camera_from_ego[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    planning = cast(BevformerConfig, policy.policy_config)
    steps = planning.trajectory_num_steps
    # A straight logged drive at 10 m/s, from which a perturbed sample recovers.
    seconds = torch.arange(1, steps + 1, dtype=torch.float32) * 0.1
    trajectory = torch.zeros(steps, 3)
    trajectory[:, 0] = 10.0 * seconds
    path_config = planning.planning_config.path_config
    assert path_config is not None
    path = torch.zeros(path_config.num_points, 3)
    path[:, 0] = torch.linspace(0.0, 40.0, path_config.num_points)
    return {
        "velocity": torch.tensor([10.0]),
        "trajectory": trajectory,
        "path": path,
        "action": torch.zeros(steps, 2),
        "bev_semantic_wide": torch.zeros(2 * wide.bev_height_pixel, wide.bev_width_pixel, dtype=torch.uint8),
        # As the store holds it: one flag per frame its build supervised.
        "bev_semantic_has_map": torch.tensor([True]),
        "agent_boxes": boxes,
        "camera_from_bev": camera_from_ego.expand(2, 1, 4, 4),
        "camera_model": camera_model.expand(2, 1, -1),
    }


def _labels(policy: BevformerPolicy, perturbation: torch.Tensor | None = None) -> RotateShiftLabels:
    cached = _cached(policy)
    if perturbation is not None:
        policy._drawn = (cached, perturbation)  # pyright: ignore[reportPrivateUsage]
    return cast(RotateShiftLabels, policy.build_labels(MagicMock(spec=SceneAPI), cached))


def test_without_the_planner_the_wide_policy_builds_the_perception_labels_alone() -> None:
    labels = _labels(BevformerPolicy(PolicyConfig(bevformer_config=_config(use_detr=False))))

    assert labels.trajectory is None
    assert labels.action is None
    assert labels.path is None
    assert labels.recovery_trajectory is None
    assert labels.center_net is not None
    assert float(labels.center_net.center_net_heatmap.max()) == pytest.approx(1.0)
    assert labels.image_detr is None


def test_a_perturbation_without_the_planner_is_refused() -> None:
    with pytest.raises(ValueError, match="needs the planning decoder"):
        replace(_config(use_detr=False), camera_rotate_shift_probability=0.5)


def test_unmoved_the_detr_targets_are_the_boxes_a_current_camera_sees() -> None:
    labels = _labels(BevformerPolicy(PolicyConfig(bevformer_config=_config(use_detr=True))))

    assert labels.image_detr is not None
    num_classes = 4
    assert labels.image_detr.detr_box_classes[0].tolist() == [0, 0] + [num_classes] * 88
    expected = torch.tensor([[20.3, 1.2, 4.5, 2.0, 7.0], [28.0, -6.0, 5.0, 2.1, 0.0]])
    torch.testing.assert_close(labels.image_detr.detr_boxes[0, :2, [0, 1, 2, 3, 5]], expected, atol=1e-4, rtol=0)


def test_in_a_shifted_frame_the_detr_targets_are_the_moved_boxes() -> None:
    policy = BevformerPolicy(PolicyConfig(bevformer_config=_config(use_detr=True, planner=True)))
    perturbation = torch.tensor([0.5, 0.0])

    labels = _labels(policy, perturbation)

    assert labels.image_detr is not None
    assert labels.image_detr.detr_box_classes[0, :2].tolist() == [0, 0]
    moved = moved_boxes(camera_row_boxes(_cached(policy)["agent_boxes"], _CURRENT_ROW), perturbation)[:2]
    torch.testing.assert_close(labels.image_detr.detr_boxes[0, :2, :2], moved[:, :2], atol=1e-4, rtol=0)


def _labels_with_a_far_box(detr_config: DetrConfig) -> RotateShiftLabels:
    """The labels with one more vehicle 200 m ahead in the stored boxes, which the camera sees."""
    config = replace(_config(use_detr=True), image_detr_config=detr_config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    cached = _cached(policy)
    far_box = torch.zeros(1, 1 + NUM_BOX_COLUMNS)
    far_box[0, 0] = _CURRENT_ROW
    far_box[0, 1:6] = torch.tensor([200.0, 3.0, 0.0, 4.5, 2.0])
    far_box[0, 6] = int(DefaultBoxDetectionLabel.VEHICLE)
    cached["agent_boxes"] = torch.cat([cached["agent_boxes"], far_box])
    return cast(RotateShiftLabels, policy.build_labels(MagicMock(spec=SceneAPI), cached))


def test_the_detr_targets_reach_past_the_bev_grid_as_far_as_the_label_region() -> None:
    within_grid = _labels_with_a_far_box(
        DetrConfig(use_detr=True, max_x_m=None, min_y_m=None, max_y_m=None),
    ).image_detr
    to_256_m = _labels_with_a_far_box(DetrConfig(use_detr=True, max_x_m=256.0)).image_detr

    assert within_grid is not None
    assert to_256_m is not None
    assert within_grid.detr_box_classes[0, :3].tolist() == [0, 0, 4]
    assert to_256_m.detr_box_classes[0, :3].tolist() == [0, 0, 0]
    torch.testing.assert_close(to_256_m.detr_boxes[0, 2, :4], torch.tensor([200.0, 3.0, 4.5, 2.0]))


def test_detr_labels_past_the_grid_from_the_center_net_maps_are_refused() -> None:
    config = replace(_config(use_detr=True), image_detr_config=DetrConfig(use_detr=True, max_x_m=256.0))

    with pytest.raises(ValueError, match="end at the BEV grid"):
        build_image_detr_labels(MagicMock(spec=SceneAPI), {}, MagicMock(spec=CenterNetLabels), config)


def test_a_tube_keeps_an_agent_in_one_slot_across_the_rows_and_marks_the_rows_that_do_not_see_it() -> None:
    """Two tracked cars now; one second earlier only the first, 2 m further back: the second car's past row is empty."""
    config = replace(
        _config(use_detr=True),
        image_detr_config=DetrConfig(use_detr=True, frames=DetrFrames.tube, num_denoising_groups=0),
    )
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    cached = _cached(policy)
    current = cached["agent_boxes"]
    current[:, 1 + BOX_TRACK_COLUMN] = torch.tensor([10.0, 11.0, 12.0])
    past = current[:1].clone()
    past[:, 0] = 0
    past[:, 1] -= 2.0
    cached["agent_boxes"] = torch.cat([past, current])

    labels = cast(RotateShiftLabels, policy.build_labels(MagicMock(spec=SceneAPI), cached)).image_detr

    assert labels is not None
    num_classes = config.box_detection_config.num_box_classes
    assert labels.detr_box_classes.shape == (2, config.box_detection_config.max_num_boxes)
    # Nearest first at the latest seen row: the first car, then the second.
    assert labels.detr_box_classes[:, :2].tolist() == [[0, num_classes], [0, 0]]
    torch.testing.assert_close(
        labels.detr_boxes[:, 0, 0],
        torch.tensor([_BOXES[0, 0] - 2.0, _BOXES[0, 0]], dtype=torch.float32),
    )


def test_the_stored_map_flag_is_one_flag_per_label_frame() -> None:
    """The store holds the flag with a frame axis; the labels must not stack a second one on it."""
    policy = BevformerPolicy(PolicyConfig(bevformer_config=_config(use_detr=False, planner=True)))

    labels = _labels(policy)

    assert labels.bev_semantic is not None
    assert labels.bev_semantic.bev_semantic.shape[0] == 1
    assert labels.bev_semantic.bev_semantic_has_map.shape == (1,)
    assert labels.bev_semantic.bev_semantic_has_box_annotations.shape == (1,)


def test_the_rotate_shift_starts_at_its_epoch() -> None:
    config = replace(
        _config(use_detr=False, planner=True),
        camera_rotate_shift_probability=1.0,
        camera_rotate_shift_after_epochs=2,
    )
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    cached = {
        **_cached(policy),
        "camera_feature": torch.zeros(3, 8, 8, dtype=torch.uint8),
        "velocity_vector": torch.tensor([10.0, 0.0]),
        "acceleration_vector": torch.zeros(2),
    }

    def drawn() -> list[bool]:
        return [
            bool(policy.build_features(MagicMock(spec=SceneAPI), cached).camera_rotate_shift.any()) for _ in range(20)
        ]

    policy.on_train_epoch_start(0)
    before = drawn()
    policy.on_train_epoch_start(2)
    after = drawn()

    assert not any(before)
    assert any(after)
