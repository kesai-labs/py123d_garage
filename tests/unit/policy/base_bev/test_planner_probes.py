# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The probes of the speed gain callback: a consistently faster scene and a lead agent just ahead."""

from __future__ import annotations

import torch

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import CenterNetLabels
from py123d_garage.policy.base_bev.training_callbacks import lead_agent_ahead, scaled_past_poses


def _pose(x: float, y: float, yaw: float) -> torch.Tensor:
    pose = torch.eye(4)
    pose[0, 0], pose[0, 1], pose[1, 0], pose[1, 1] = (
        torch.cos(torch.tensor(yaw)),
        -torch.sin(torch.tensor(yaw)),
        torch.sin(torch.tensor(yaw)),
        torch.cos(torch.tensor(yaw)),
    )
    pose[0, 3], pose[1, 3] = x, y
    return pose


def test_the_past_rows_move_factor_times_further_and_the_anchor_stays() -> None:
    extrinsic = _pose(1.5, 0.2, 0.1)
    # The past row's ego was 8 m behind and turned a little; camera_from_bev = extrinsic @ ego_from_bev.
    past_ego, anchor_ego = _pose(-8.0, 0.5, 0.05), torch.eye(4)
    camera_from_bev = torch.stack([extrinsic @ torch.linalg.inv(past_ego), extrinsic @ anchor_ego])[None, :, None]
    scaled = scaled_past_poses(camera_from_bev, 1.1)
    torch.testing.assert_close(scaled[:, -1], camera_from_bev[:, -1])
    relative = torch.linalg.solve(scaled[0, 1, 0], scaled[0, 0, 0])
    original = torch.linalg.solve(camera_from_bev[0, 1, 0], camera_from_bev[0, 0, 0])
    torch.testing.assert_close(relative[:3, 3], 1.1 * original[:3, 3])
    torch.testing.assert_close(relative[:3, :3], original[:3, :3])


def _center_net(config: BevformerConfig, boxes: list[tuple[int, float, float]]) -> CenterNetLabels:
    """One sample per box (class, x, y) in meters, written as the label builder does."""
    lidar = config.lidar_config
    pixels_per_meter = lidar.bev_pixels_per_meter / config.bev_semantic_config.bev_downsample_factor
    height = round((lidar.bev_max_y_m - lidar.bev_min_y_m) * pixels_per_meter)
    width = round((lidar.bev_max_x_m - lidar.bev_min_x_m) * pixels_per_meter)
    batch = len(boxes)
    labels = CenterNetLabels(
        center_net_heatmap=torch.zeros(batch, config.box_detection_config.num_box_classes, height, width),
        center_net_wh=torch.zeros(batch, 2, height, width),
        center_net_offset=torch.zeros(batch, 2, height, width),
        center_net_yaw=torch.zeros(batch, 2, height, width),
        center_net_pixel_weight=torch.zeros(batch, 2, height, width),
        center_net_avg_factor=torch.ones(batch),
        center_net_has_box_annotations=torch.ones(batch, dtype=torch.bool),
    )
    for sample, (box_class, x, y) in enumerate(boxes):
        column = (x - lidar.bev_min_x_m) * pixels_per_meter
        row = (y - lidar.bev_min_y_m) * pixels_per_meter
        column_index, row_index = int(column), int(row)
        labels.center_net_heatmap[sample, box_class, row_index, column_index] = 1.0
        labels.center_net_pixel_weight[sample, :, row_index, column_index] = 1.0
        labels.center_net_offset[sample, :, row_index, column_index] = torch.tensor(
            [column - column_index, row - row_index],
        )
    return labels


def test_a_lead_agent_is_a_moving_class_just_ahead_in_the_ego_corridor() -> None:
    config = BevformerConfig(trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000))
    vehicle, static = 0, 3
    labels = _center_net(
        config,
        [(vehicle, 12.0, 0.5), (vehicle, 12.0, 6.0), (vehicle, 40.0, 0.0), (vehicle, -6.0, 0.0), (static, 12.0, 0.0)],
    )
    torch.testing.assert_close(lead_agent_ahead(labels, config), torch.tensor([True, False, False, False, False]))
    labels.center_net_has_box_annotations[0] = False
    assert not bool(lead_agent_ahead(labels, config)[0])
