# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The stored boxes' LiDAR filter: boxes with too few points drop, boxes of a log without LiDAR stay."""

from __future__ import annotations

import torch

from py123d_garage.policy.base_bev.camera_rotate_shift import (
    BOX_LIDAR_POINTS_COLUMN,
    NUM_BOX_COLUMNS,
    boxes_with_lidar_points,
)


def test_boxes_with_too_few_points_drop_and_unknown_counts_stay() -> None:
    boxes = torch.zeros(4, NUM_BOX_COLUMNS)
    boxes[:, BOX_LIDAR_POINTS_COLUMN] = torch.tensor([0.0, 4.0, 5.0, -1.0])
    assert boxes_with_lidar_points(boxes, 0) is boxes
    kept = boxes_with_lidar_points(boxes, 5)
    assert kept[:, BOX_LIDAR_POINTS_COLUMN].tolist() == [5.0, -1.0]
