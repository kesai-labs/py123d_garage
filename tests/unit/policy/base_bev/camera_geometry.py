# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""A forward-looking pinhole camera geometry for every frame and view of a config's canvas, for tests."""

from __future__ import annotations

import torch
from py123d.datatypes import CameraID, PinholeCameraMetadata, PinholeDistortion, PinholeIntrinsics
from py123d.geometry import PoseSE3

from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
from py123d_garage.policy.base_bev.features import _camera_model_parameters

_NUPLAN_DISTORTION = PinholeDistortion(k1=-0.356123, k2=0.172545, p1=-0.00213, p2=0.000464, k3=-0.05231)


def _pinhole(distortion: PinholeDistortion | None, width: int = 1920, height: int = 1080) -> PinholeCameraMetadata:
    return PinholeCameraMetadata(
        camera_name="CAM_F0",
        camera_id=CameraID.PCAM_F0,
        intrinsics=PinholeIntrinsics(fx=1545.0, fy=1545.0, cx=960.0, cy=560.0),
        distortion=distortion,
        width=width,
        height=height,
        camera_to_imu_se3=PoseSE3.identity(),
        is_undistorted=distortion is None,
    )


def camera_geometry(config: BevPolicyConfig, batch_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """
    The camera_from_bev and camera_model of a nuPlan pinhole looking forward, for every canvas row and tile.

    Args:
        config: the policy config whose camera config sets the rows and tiles.
        batch_size: the batch.

    Returns:
        camera_from_bev (batch, frames, views, 4, 4) and camera_model (batch, frames, views, parameters).
    """
    camera = config.camera_config
    num_frames = 1 + camera.num_past_camera_rows if camera.past_camera_offset_us else 1
    num_views = max((len(camera_ids) for camera_ids in camera.input_cameras.values()), default=1)
    camera_from_ego = torch.eye(4)
    camera_from_ego[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    return (
        camera_from_ego.expand(batch_size, num_frames, num_views, 4, 4).contiguous(),
        camera_model.expand(batch_size, num_frames, num_views, -1).contiguous(),
    )
