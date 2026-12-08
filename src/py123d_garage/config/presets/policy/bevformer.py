# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The BEVFormer twin of the latent TransFuser recipe: the same inputs, plan and planner, BEVFormer as the BEV encoder."""

from __future__ import annotations

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.presets.sensor.camera_history import camera_history
from py123d_garage.config.presets.sensor.multi_views import multi_views
from py123d_garage.config.schema.policy.base_bev_config import (
    BevSemanticConfig,
    CameraConfig,
    CenterNetConfig,
    LidarConfig,
    PlanningConfig,
)
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig


def bevformer(*, num_views: int = 1, num_past_frames: int = 1) -> BevformerConfig:
    """
    The latent TransFuser recipe's config with BEVFormer in place of the TransFuser BEV encoder.

    Args:
        num_views: camera views side by side, see multi_views.
        num_past_frames: past camera frames 1 s apart above the current one, see camera_history.

    Returns:
        the policy config.
    """
    camera_config = camera_history(multi_views(CameraConfig(), num_views), num_past_frames)
    return BevformerConfig(
        # A plan every 0.1 s for 6.4 s.
        trajectory_offsets_us=uniform_offsets_us(100_000, 6_400_000),
        required_target_point_distances_m=[45.0],
        camera_config=camera_config,
        lidar_config=LidarConfig(
            bev_min_x_m=0.0,
            bev_max_x_m=64.0,
            bev_min_y_m=-32.0,
            bev_max_y_m=32.0,
            lidar_horizon_us=0,
        ),
        # The default Triton deformable sampling kernel stays on.
        bev_encoder_config=BevEncoderConfig(),
        bev_semantic_config=BevSemanticConfig(map_z_gate_m=3.0),
        # Box velocities need a past frame to see the motion in.
        box_detection_config=CenterNetConfig(predict_box_velocity=num_past_frames > 0),
        # DETR targets on every box a camera sees up to 256 m ahead and 256 m to the side, past the BEV grid.
        # The latent TransFuser decoder: waypoints, unicycle actions and the 32-point path, the waypoints not reading
        # the actions, the path reading neither.
        planning_config=PlanningConfig(),
    )
