# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""How many camera views a policy reads, side by side in its stitched image."""

from __future__ import annotations

from dataclasses import replace

from py123d_garage.config.schema.policy.base_bev_config import CameraConfig
from py123d_garage.py123d_help.misc import FRONT_CAMERAS, FRONT_CENTER_CAMERA


def multi_views(camera_config: CameraConfig, num_views: int, view_width: int = 352) -> CameraConfig:
    """
    The camera config with num_views cameras side by side, each view_width wide.

    Args:
        camera_config: the camera config to change.
        num_views: 1 for the front center camera, 3 for the front left, center and right cameras.
        view_width: width of one view in the stitched image, in pixels.

    Returns:
        the camera config with those cameras and the stitched image's width.

    Raises:
        ValueError: for another number of views.
    """
    if num_views == 1:
        input_cameras = FRONT_CENTER_CAMERA
    elif num_views == 3:
        input_cameras = FRONT_CAMERAS
    else:
        raise ValueError(f"num_views must be 1 or 3, got {num_views}")
    return replace(camera_config, input_cameras=input_cameras, image_width=num_views * view_width)
