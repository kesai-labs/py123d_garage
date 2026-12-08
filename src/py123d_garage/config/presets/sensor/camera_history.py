# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""How many past camera frames a policy reads, as rows stacked above the current frame in its stitched image."""

from __future__ import annotations

from dataclasses import replace

from py123d_garage.config.schema.policy.base_bev_config import CameraConfig


def camera_history(
    camera_config: CameraConfig,
    num_past_frames: int,
    row_height: int = 256,
    past_frame_interval_us: int = 1_000_000,
) -> CameraConfig:
    """
    The camera config with num_past_frames past frames above the current one, each row_height tall.

    Args:
        camera_config: the camera config to change.
        num_past_frames: past frames; 0 reads the current frame only.
        row_height: height of one frame's row in the stitched image, in pixels.
        past_frame_interval_us: time between the frames.

    Returns:
        the camera config with those rows and the stitched image's height.

    Raises:
        ValueError: for a negative number of past frames.
    """
    if num_past_frames < 0:
        raise ValueError(f"num_past_frames must be 0 or more, got {num_past_frames}")
    return replace(
        camera_config,
        past_camera_offset_us=past_frame_interval_us if num_past_frames else 0,
        # The schema needs one row even when the offset turns the past rows off.
        num_past_camera_rows=max(num_past_frames, 1),
        image_height=(1 + num_past_frames) * row_height,
    )
