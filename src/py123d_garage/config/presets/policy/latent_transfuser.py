# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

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
from py123d_garage.config.schema.policy.transfuser_config import BevEncoderConfig, TransfuserConfig


def latent_transfuser(*, num_views: int = 1, num_past_frames: int = 1) -> TransfuserConfig:
    """
    LTF for the nuPlan, Physical-AI-AV and NuRec mix, with a 6.4 s plan.

    Args:
        num_views: camera views side by side, see multi_views.
        num_past_frames: past camera frames 1 s apart above the current one, see camera_history.

    Returns:
        the policy config.
    """
    camera_config = camera_history(multi_views(CameraConfig(), num_views), num_past_frames)
    return TransfuserConfig(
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
        bev_encoder_config=BevEncoderConfig(latent=True),
        bev_semantic_config=BevSemanticConfig(map_z_gate_m=3.0),
        # Box velocities need a past frame to see the motion in.
        box_detection_config=CenterNetConfig(predict_box_velocity=num_past_frames > 0),
        # The decoder of the released checkpoints: the waypoints do not read the actions, the path reads neither.
        planning_config=PlanningConfig(),
    )
