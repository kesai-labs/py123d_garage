# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The BEV policies' input tensors and their builders from a scene."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, cast

import cv2
import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from py123d.api import SceneAPI
from py123d.datatypes import (
    BaseCameraMetadata,
    Camera,
    FThetaCameraMetadata,
    PinholeCameraMetadata,
)
from py123d.datatypes.vehicle_state.dynamic_state import DynamicStateSE3
from py123d.geometry import Point3DIndex
from py123d.geometry.transform import abs_to_rel_se2_array

from py123d_garage.api.abstract_policy_tensors import AbstractFeatures
from py123d_garage.common.sensor.point_cloud_ground_removal import remove_ground
from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig, CameraConfig, LidarConfig
from py123d_garage.py123d_help.scene_readers import (
    CameraFrame,
    accumulate_lidar_in_anchor_frame,
    anchor_ego_state_se3,
    camera_at_anchor,
    interpolate_ego_se2_at,
    read_speed_from_poses,
    sample_past_camera,
)


@dataclass(frozen=True)
class BevFeatures(AbstractFeatures):
    """The BEV policies' input tensors."""

    # Stitched camera image in [0, 255], past rows above the anchor row.
    camera_feature: jt.UInt8[
        torch.Tensor,
        "*batch 3 camera_height camera_width",
    ]
    # Ego speed at the anchor in m/s.
    velocity: jt.Float[torch.Tensor, "*batch 1"]
    # Ego velocity (v_x, v_y) at the anchor in m/s, in the ego frame.
    velocity_vector: jt.Float[torch.Tensor, "*batch 2"] | None = None
    # Ego acceleration (a_x, a_y) at the anchor in m/s^2, in the ego frame.
    acceleration_vector: jt.Float[torch.Tensor, "*batch 2"] | None = None
    # Past ego poses (x, y, yaw) relative to the anchor, oldest first; None without ego history.
    ego_history: jt.Float[torch.Tensor, "*batch steps 3"] | None = None
    # LiDAR BEV point-count raster in [0, 1]; None in latent mode.
    lidar_feature: jt.Float[torch.Tensor, "*batch 1 lidar_height lidar_width"] | None = None


@dataclass(frozen=True, kw_only=True)
class BevCameraGeometryFeatures(BevFeatures):
    """The input tensors of the BEV policies whose encoder projects the BEV grid into the cameras."""

    # Per camera row and tile: the camera at capture from the BEV frame, the anchor's rear axle lowered to the ground.
    camera_from_bev: jt.Float[torch.Tensor, "*batch frames views 4 4"]
    # Per camera row and tile: the lens, columns by CameraModelIndex.
    camera_model: jt.Float[torch.Tensor, "*batch frames views parameters"]


def build_camera_feature(
    frame_rows: list[list[CameraFrame]],
    config: BevPolicyConfig,
) -> jt.UInt8[torch.Tensor, "3 camera_height camera_width"]:
    """
    Stitched camera image of the anchor frame, below the past frames (oldest on top) when past_camera_offset_us is set.

    Args:
        frame_rows: the frames of every row of the stitched image, from camera_frame_rows
        config: global config dataclass of the BEV policy

    Returns:
        camera image with values in [0, 255]; the BEV encoder normalizes it
    """
    row_height = config.camera_config.image_height // len(frame_rows)
    stitched_image = np.concatenate([_camera_row(frames, config, row_height) for frames in frame_rows], axis=0)
    return torch.as_tensor(stitched_image).permute(2, 0, 1).contiguous()


# The frame rows of the sample a worker built last, by its scene object and camera layout. The object, not its log and
# scene names: an online scene has neither, and its frames change with every plan.
_LAST_FRAME_ROWS: list[tuple[SceneAPI, tuple[Any, ...], list[list[CameraFrame]]]] = []


def camera_frame_rows(scene_api: SceneAPI, config: BevPolicyConfig) -> list[list[CameraFrame]]:
    """
    The frames of every row of the stitched camera image, top to bottom: the past rows oldest first, then the anchor row.

    Args:
        scene_api: scene interface anchored at the current frame
        config: global config dataclass of the BEV policy

    Returns:
        one frame per input camera in stitch order for each row; one row without past_camera_offset_us
    """
    camera = config.camera_config
    camera_ids = camera.input_cameras[scene_api.scene_metadata.dataset]
    # A sample's features and labels each ask for its frames; decoding them once saves most of a video decode.
    key = (tuple(camera_ids), camera.past_camera_offset_us, camera.num_past_camera_rows)
    if _LAST_FRAME_ROWS and _LAST_FRAME_ROWS[0][0] is scene_api and _LAST_FRAME_ROWS[0][1] == key:
        return _LAST_FRAME_ROWS[0][2]
    rows = _read_camera_frame_rows(scene_api, config)
    _LAST_FRAME_ROWS[:] = [(scene_api, key, rows)]
    return rows


def _read_camera_frame_rows(scene_api: SceneAPI, config: BevPolicyConfig) -> list[list[CameraFrame]]:
    """
    Reads the frames of camera_frame_rows from the scene.

    Args:
        scene_api: scene interface anchored at the current frame
        config: global config dataclass of the BEV policy

    Returns:
        one frame per input camera in stitch order for each row
    """
    camera = config.camera_config
    camera_ids = camera.input_cameras[scene_api.scene_metadata.dataset]
    frames = [camera_at_anchor(scene_api, camera_id) for camera_id in camera_ids]
    if not camera.past_camera_offset_us:
        return [frames]

    # Per camera, the past frames nearest first; a rollout younger than a row repeats the oldest frame it has.
    past_frames_by_camera: list[list[CameraFrame]] = []
    for camera_id, frame in zip(camera_ids, frames, strict=True):
        filled = [frame]
        for past in sample_past_camera(
            scene_api,
            camera_id,
            anchor_timestamp_us=frame.timestamp.time_us,
            horizon_us=camera.past_camera_offset_us * camera.num_past_camera_rows,
            interval_us=camera.past_camera_offset_us,
        ):
            filled.append(filled[-1] if past is None else past)
        past_frames_by_camera.append(filled[1:])
    return [
        *(
            [past_frames[row] for past_frames in past_frames_by_camera]
            for row in reversed(range(camera.num_past_camera_rows))
        ),
        frames,
    ]


def camera_resize_name(camera_config: CameraConfig) -> str:
    """
    Names how the camera rows are resized, for the signature of every stored camera image.

    Args:
        camera_config: the camera section of the policy config.

    Returns:
        the resize mode's name.
    """
    return "area_down_linear_up" if camera_config.area_camera_resize else "bilinear"


def _camera_row(
    frames: list[CameraFrame],
    config: BevPolicyConfig,
    height: int,
) -> jt.UInt8[npt.NDArray[np.uint8], "row_height image_width 3"]:
    """
    Stitches the input cameras left to right into one resized image row.

    Args:
        frames: one frame per input camera, in stitch order
        config: global config dataclass of the BEV policy
        height: the row's height in pixels

    Returns:
        the row image
    """
    camera = config.camera_config
    stitched_image = np.concatenate([frame.image for frame in frames], axis=1)
    # With area_camera_resize, area averaging when the row shrinks, as every camera does here: bilinear reads 4 pixels
    # per output pixel, which at a 5x reduction skips most of the image and aliases. Bilinear where a row would grow,
    # which area averaging is not made for.
    shrinks = camera.image_width <= stitched_image.shape[1] and height <= stitched_image.shape[0]
    interpolation = cv2.INTER_AREA if camera.area_camera_resize and shrinks else cv2.INTER_LINEAR
    return cast(
        "npt.NDArray[np.uint8]",
        cv2.resize(stitched_image, (camera.image_width, height), interpolation=interpolation),
    )


class CameraModelIndex(IntEnum):
    """Columns of the camera_model feature: a pinhole lens, distortion zero when undistorted, or an f-theta lens."""

    IS_FTHETA = 0
    WIDTH = 1
    HEIGHT = 2
    CX = 3
    CY = 4
    FX = 5
    FY = 6
    SKEW = 7
    K1 = 8
    K2 = 9
    P1 = 10
    P2 = 11
    K3 = 12
    FW_POLY_0 = 13
    FW_POLY_1 = 14
    FW_POLY_2 = 15
    FW_POLY_3 = 16
    FW_POLY_4 = 17
    FW_POLY_5 = 18
    # Squared normalized radius where the pinhole radial distortion turns back, infinite without one.
    MAX_RADIUS_SQUARED = 19


def _camera_model_parameters(metadata: BaseCameraMetadata) -> jt.Float64[npt.NDArray[np.float64], " parameters"]:
    """
    The lens of one camera in the CameraModelIndex columns.

    Args:
        metadata: the camera.

    Returns:
        the parameters.

    Raises:
        ValueError: for a lens model other than pinhole and f-theta.
    """
    parameters = np.zeros(len(CameraModelIndex))
    parameters[CameraModelIndex.WIDTH] = metadata.width
    parameters[CameraModelIndex.HEIGHT] = metadata.height
    parameters[CameraModelIndex.MAX_RADIUS_SQUARED] = np.inf
    if isinstance(metadata, FThetaCameraMetadata):
        ftheta_intrinsics = metadata.intrinsics
        assert ftheta_intrinsics is not None
        parameters[CameraModelIndex.IS_FTHETA] = 1.0
        parameters[CameraModelIndex.CX] = ftheta_intrinsics.cx
        parameters[CameraModelIndex.CY] = ftheta_intrinsics.cy
        parameters[CameraModelIndex.FW_POLY_0 : CameraModelIndex.FW_POLY_5 + 1] = ftheta_intrinsics.fw_poly
    elif isinstance(metadata, PinholeCameraMetadata):
        pinhole_intrinsics = metadata.intrinsics
        assert pinhole_intrinsics is not None
        parameters[CameraModelIndex.CX] = pinhole_intrinsics.cx
        parameters[CameraModelIndex.CY] = pinhole_intrinsics.cy
        parameters[CameraModelIndex.FX] = pinhole_intrinsics.fx
        parameters[CameraModelIndex.FY] = pinhole_intrinsics.fy
        parameters[CameraModelIndex.SKEW] = pinhole_intrinsics.skew
        distortion = metadata.distortion
        if distortion is not None and not metadata.is_undistorted:
            parameters[CameraModelIndex.K1] = distortion.k1
            parameters[CameraModelIndex.K2] = distortion.k2
            parameters[CameraModelIndex.P1] = distortion.p1
            parameters[CameraModelIndex.P2] = distortion.p2
            parameters[CameraModelIndex.K3] = distortion.k3
            radius_squared = np.linspace(0.0, 10.0, 100_001) ** 2
            radial_slope = 1.0 + radius_squared * (
                3.0 * distortion.k1 + radius_squared * (5.0 * distortion.k2 + radius_squared * 7.0 * distortion.k3)
            )
            fold_indices = np.flatnonzero(radial_slope <= 0.0)
            if fold_indices.size:
                parameters[CameraModelIndex.MAX_RADIUS_SQUARED] = radius_squared[fold_indices[0]]
    else:
        raise ValueError(
            f"camera {metadata.camera_name} has a {metadata.camera_model.name} lens, not pinhole or f-theta",
        )
    return parameters


def build_camera_geometry(
    scene_api: SceneAPI,
    frame_rows: list[list[CameraFrame]],
    config: BevPolicyConfig,
) -> tuple[
    jt.Float[torch.Tensor, "frames views 4 4"],
    jt.Float[torch.Tensor, "frames views parameters"],
]:
    """
    Pose and lens of every frame of the stitched camera image, in its row and tile order.

    Args:
        scene_api: scene interface anchored at the current frame
        frame_rows: the frames of every row of the stitched image, from camera_frame_rows
        config: global config dataclass of the BEV policy

    Returns:
        each frame's camera at capture from the BEV frame, and its lens in the CameraModelIndex columns

    Raises:
        ValueError: if the input cameras differ in image size, so the stitched image has no equal tiles.
    """
    ego_state = anchor_ego_state_se3(scene_api)
    ego_metadata = ego_state.metadata
    rear_axle_from_bev = np.eye(4)
    # Heights in the BEV frame count from the ground, which lies half the vehicle height below its center.
    rear_axle_from_bev[2, 3] = ego_metadata.rear_axle_to_center_vertical - ego_metadata.half_height
    global_from_bev = ego_state.rear_axle_se3.transformation_matrix @ rear_axle_from_bev
    camera_from_bev: list[list[npt.NDArray[np.float64]]] = []
    camera_model: list[list[npt.NDArray[np.float64]]] = []
    for frames in frame_rows:
        camera_from_bev.append([])
        camera_model.append([])
        for frame in frames:
            assert isinstance(frame, Camera)
            camera_from_bev[-1].append(
                np.linalg.inv(frame.camera_to_global_se3.transformation_matrix) @ global_from_bev,
            )
            camera_model[-1].append(_camera_model_parameters(frame.metadata))
    image_sizes = {(frame.metadata.width, frame.metadata.height) for frames in frame_rows for frame in frames}
    if len(image_sizes) > 1:
        raise ValueError(f"the input cameras must share one image size to tile the stitched image, got {image_sizes}")
    return (
        torch.as_tensor(np.array(camera_from_bev), dtype=torch.float32),
        torch.as_tensor(np.array(camera_model), dtype=torch.float32),
    )


def build_lidar_feature(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> jt.Float[torch.Tensor, "1 lidar_height lidar_width"]:
    """
    Rasterized LiDAR BEV histogram, with past sweeps accumulated into the anchor frame.

    Args:
        scene_api: scene interface anchored at the current frame
        config: global config dataclass of the BEV policy

    Returns:
        normalized point-count raster on the BEV grid
    """
    assert config.lidar_config.lidar_in_channels == 1, "Only single-channel LiDAR rasters are supported."

    lidar_xyz = accumulate_lidar_in_anchor_frame(
        scene_api,
        config.lidar_config.lidar_horizon_us,
        config.lidar_config.lidar_interval_us,
    )

    z = lidar_xyz[..., Point3DIndex.Z]
    lidar_xyz = lidar_xyz[(z > config.lidar_config.lidar_min_height_m) & (z < config.lidar_config.lidar_max_height_m)]
    if config.lidar_config.remove_lidar_ground_points:
        lidar_xyz = _drop_ground_points(lidar_xyz, config.lidar_config)

    return _rasterize_bev(lidar_xyz, config.lidar_config)


def build_velocity(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> jt.Float[torch.Tensor, " 1"]:
    """
    The ego speed of the anchor frame.

    Args:
        scene_api: scene interface anchored at the current frame
        config: global config dataclass of the BEV policy

    Returns:
        the ego speed in m/s
    """
    window_us = config.planning_conditioning_config.speed_from_poses_window_us
    speed = read_speed_from_poses(scene_api, window_us) if window_us else None
    if speed is None:
        speed = float(np.linalg.norm(_dynamic_state(scene_api).velocity_2d.array))
    return torch.tensor([speed], dtype=torch.float32)


def build_velocity_vector(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> jt.Float[torch.Tensor, " 2"]:
    """
    The ego velocity vector of the anchor frame.

    Args:
        scene_api: scene interface anchored at the current frame
        config: global config dataclass of the BEV policy

    Returns:
        the ego velocity (v_x, v_y) in m/s, in the ego frame
    """
    del config
    return torch.tensor(_dynamic_state(scene_api).velocity_2d.array, dtype=torch.float32)


def build_acceleration_vector(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> jt.Float[torch.Tensor, " 2"]:
    """
    The ego acceleration vector of the anchor frame.

    Args:
        scene_api: scene interface anchored at the current frame
        config: global config dataclass of the BEV policy

    Returns:
        the ego acceleration (a_x, a_y) in m/s^2, in the ego frame
    """
    del config
    return torch.tensor(_dynamic_state(scene_api).acceleration_2d.array, dtype=torch.float32)


def _dynamic_state(scene_api: SceneAPI) -> DynamicStateSE3:
    """
    Reads the ego dynamic state of the anchor frame.

    Args:
        scene_api: scene interface anchored at the current frame

    Returns:
        the anchor's ego velocity and acceleration state
    """
    ego_state_se3 = anchor_ego_state_se3(scene_api)
    dynamic_state_se3 = ego_state_se3.dynamic_state_se3
    assert dynamic_state_se3 is not None, "Ego dynamic state should be available for feature computation!"
    return dynamic_state_se3


def build_ego_history(
    scene_api: SceneAPI,
    config: BevPolicyConfig,
) -> jt.Float[torch.Tensor, "steps 3"]:
    """
    The ego's past poses relative to the anchor, oldest step first, in meters and radians.

    Args:
        scene_api: scene interface anchored at the current frame
        config: global config dataclass of the BEV policy

    Returns:
        the past ego poses as (x, y, yaw), relative to the anchor
    """
    conditioning = config.planning_conditioning_config
    num_steps = config.ego_history_num_steps
    ego_state_se3 = anchor_ego_state_se3(scene_api)

    anchor_timestamp_us = ego_state_se3.timestamp.time_us
    lookback_us = np.arange(num_steps, 0, -1, dtype=np.int64) * np.int64(conditioning.ego_history_interval_us)
    poses_se2 = interpolate_ego_se2_at(
        scene_api,
        anchor_timestamp_us - lookback_us,
        boundary_tolerance_us=conditioning.ego_history_interval_us,
    )
    relative_se2 = abs_to_rel_se2_array(
        origin=ego_state_se3.rear_axle_se2,
        pose_se2_array=poses_se2,
    )
    return torch.tensor(relative_se2, dtype=torch.float32)


def _drop_ground_points(
    lidar_xyz: jt.Float32[npt.NDArray[np.float32], "n 3"],
    lidar_config: LidarConfig,
) -> jt.Float32[npt.NDArray[np.float32], "m 3"]:
    """
    Removes the ground returns from an anchor-frame point cloud.

    Args:
        lidar_xyz: the point cloud in the anchor ego frame
        lidar_config: the LiDAR section of the BEV policy config

    Returns:
        the points that are not ground
    """
    if len(lidar_xyz) == 0:
        return lidar_xyz
    if not lidar_config.fit_ground_plane:
        return lidar_xyz[lidar_xyz[..., Point3DIndex.Z] > lidar_config.lidar_ground_z_m]
    bounds = (
        lidar_config.bev_min_x_m,
        lidar_config.bev_max_x_m,
        lidar_config.bev_min_y_m,
        lidar_config.bev_max_y_m,
    )
    return lidar_xyz[~remove_ground(lidar_xyz, bounds)]


def _rasterize_bev(
    lidar_xyz: jt.Float32[npt.NDArray[np.float32], "n 3"],
    lidar_config: LidarConfig,
) -> jt.Float[torch.Tensor, "1 lidar_height lidar_width"]:
    """
    Counts the points falling into each cell of the BEV grid.

    Args:
        lidar_xyz: the point cloud in the anchor ego frame
        lidar_config: the LiDAR section of the BEV policy config

    Returns:
        point counts clipped at the configured maximum and scaled to [0, 1]
    """
    x_bins = np.linspace(
        lidar_config.bev_min_x_m,
        lidar_config.bev_max_x_m,
        lidar_config.bev_width_pixel + 1,
    )
    y_bins = np.linspace(
        lidar_config.bev_min_y_m,
        lidar_config.bev_max_y_m,
        lidar_config.bev_height_pixel + 1,
    )
    # rows index y, columns index x
    hist = np.histogramdd(
        lidar_xyz[:, [Point3DIndex.Y, Point3DIndex.X]],
        bins=(y_bins, x_bins),
    )[0]
    hist[hist > lidar_config.max_lidar_points_per_bev_pixel] = lidar_config.max_lidar_points_per_bev_pixel
    hist = hist / lidar_config.max_lidar_points_per_bev_pixel

    return torch.tensor(hist[None].astype(np.float32))


def project_pillars(
    pillar_points_m: jt.Float[torch.Tensor, "points 3"],
    camera_from_bev: jt.Float[torch.Tensor, "batch frames views 4 4"],
    camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
) -> tuple[
    jt.Float[torch.Tensor, "batch frames views points 2"],
    jt.Bool[torch.Tensor, "batch frames views points"],
]:
    """
    Projects BEV points into every camera frame through its lens, the same way py123d's pinhole and f-theta models do.

    Args:
        pillar_points_m: the points in the BEV frame.
        camera_from_bev: each frame's camera from the BEV frame.
        camera_model: each frame's lens, columns by CameraModelIndex.

    Returns:
        the normalized (x, y) image locations, 0 to 1 across the image, and whether each point lies in front of the
        camera, inside the radius where its lens distortion holds, and inside its image.
    """
    # Training runs under bf16 autocast, whose einsum would move the projected pixels by several.
    with torch.autocast(camera_from_bev.device.type, enabled=False):
        points_camera = (
            torch.einsum("bfvij,pj->bfvpi", camera_from_bev[..., :3, :3].float(), pillar_points_m.float())
            + camera_from_bev[..., None, :3, 3].float()
        )
    x, y, depth = points_camera.unbind(-1)

    def column(index: CameraModelIndex) -> jt.Float[torch.Tensor, "batch frames views 1"]:
        return camera_model[..., index, None]

    safe_depth = torch.where(depth.abs() < 1e-6, torch.full_like(depth, 1e-6), depth)
    x_normalized = x / safe_depth
    y_normalized = y / safe_depth
    radius_squared = x_normalized.square() + y_normalized.square()
    radial = 1.0 + radius_squared * (
        column(CameraModelIndex.K1)
        + radius_squared * (column(CameraModelIndex.K2) + radius_squared * column(CameraModelIndex.K3))
    )
    x_distorted = (
        x_normalized * radial
        + 2.0 * column(CameraModelIndex.P1) * x_normalized * y_normalized
        + column(CameraModelIndex.P2) * (radius_squared + 2.0 * x_normalized.square())
    )
    y_distorted = (
        y_normalized * radial
        + column(CameraModelIndex.P1) * (radius_squared + 2.0 * y_normalized.square())
        + 2.0 * column(CameraModelIndex.P2) * x_normalized * y_normalized
    )
    pinhole_u = (
        column(CameraModelIndex.FX) * x_distorted
        + column(CameraModelIndex.SKEW) * y_distorted
        + column(CameraModelIndex.CX)
    )
    pinhole_v = column(CameraModelIndex.FY) * y_distorted + column(CameraModelIndex.CY)

    ray_angle = torch.atan2(torch.hypot(x, y), depth)
    image_radius = torch.zeros_like(ray_angle)
    for index in reversed(range(CameraModelIndex.FW_POLY_0, CameraModelIndex.FW_POLY_5 + 1)):
        image_radius = image_radius * ray_angle + camera_model[..., index, None]
    azimuth = torch.atan2(y, x)
    ftheta_u = image_radius * azimuth.cos() + column(CameraModelIndex.CX)
    ftheta_v = image_radius * azimuth.sin() + column(CameraModelIndex.CY)

    is_ftheta = column(CameraModelIndex.IS_FTHETA) > 0.5
    u = torch.where(is_ftheta, ftheta_u, pinhole_u)
    v = torch.where(is_ftheta, ftheta_v, pinhole_v)
    width = column(CameraModelIndex.WIDTH)
    height = column(CameraModelIndex.HEIGHT)
    visible = (
        (depth > 1e-6)
        & (radius_squared < column(CameraModelIndex.MAX_RADIUS_SQUARED))
        & (u >= 0.0)
        & (u < width)
        & (v >= 0.0)
        & (v < height)
    )
    # Pixel coordinates count from the first pixel's center, normalized locations from its outer edge.
    locations = torch.stack([(u + 0.5) / width, (v + 0.5) / height], -1)
    # A point level with the camera overflows the distortion polynomial, and one past its fold lands back inside the
    # image far from where it lies; the deformable attention samples every pillar height, so both point outside instead.
    usable = torch.isfinite(locations).all(-1) & (radius_squared < column(CameraModelIndex.MAX_RADIUS_SQUARED))
    return torch.where(usable[..., None], locations, -1.0), visible


# Newton steps that invert a lens; both converge to well below a pixel in a few.
_LENS_INVERSION_STEPS = 10
# Largest mismatch, in pixels, between a ray projected back through its lens and its pixel.
_LENS_INVERSION_TOLERANCE_PX = 0.05


def unproject_pixels(
    locations: jt.Float[torch.Tensor, "rays 2"],
    camera_model: jt.Float[torch.Tensor, "batch frames views parameters"],
) -> tuple[
    jt.Float[torch.Tensor, "batch frames views rays 3"],
    jt.Bool[torch.Tensor, "batch frames views rays"],
]:
    """
    Unit ray directions in the camera frame through image locations, the inverse of py123d's pinhole and f-theta lenses.

    Args:
        locations: normalized (x, y) image locations, 0 to 1 across the image.
        camera_model: each frame's lens, columns by CameraModelIndex.

    Returns:
        the ray directions, and whether the lens inverts at each location inside the radius where its distortion holds.
    """
    with torch.autocast(camera_model.device.type, enabled=False):
        camera_model = camera_model.float()

        def column(index: CameraModelIndex) -> jt.Float[torch.Tensor, "batch frames views 1"]:
            return camera_model[..., index, None]

        # Normalized locations count from the first pixel's outer edge, pixel coordinates from its center.
        u = locations[:, 0].float() * column(CameraModelIndex.WIDTH) - 0.5
        v = locations[:, 1].float() * column(CameraModelIndex.HEIGHT) - 0.5

        k1, k2, k3 = column(CameraModelIndex.K1), column(CameraModelIndex.K2), column(CameraModelIndex.K3)
        p1, p2 = column(CameraModelIndex.P1), column(CameraModelIndex.P2)
        fx, fy = column(CameraModelIndex.FX), column(CameraModelIndex.FY)
        y_distorted = (v - column(CameraModelIndex.CY)) / fy
        x_distorted = (u - column(CameraModelIndex.CX) - column(CameraModelIndex.SKEW) * y_distorted) / fx

        def distort(
            x: torch.Tensor,
            y: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            radius_squared = x.square() + y.square()
            radial = 1.0 + radius_squared * (k1 + radius_squared * (k2 + radius_squared * k3))
            radial_slope = k1 + radius_squared * (2.0 * k2 + 3.0 * radius_squared * k3)
            distorted_x = x * radial + 2.0 * p1 * x * y + p2 * (radius_squared + 2.0 * x.square())
            distorted_y = y * radial + p1 * (radius_squared + 2.0 * y.square()) + 2.0 * p2 * x * y
            jacobian_xx = radial + 2.0 * x.square() * radial_slope + 2.0 * p1 * y + 6.0 * p2 * x
            jacobian_xy = 2.0 * x * y * radial_slope + 2.0 * p1 * x + 2.0 * p2 * y
            jacobian_yy = radial + 2.0 * y.square() * radial_slope + 6.0 * p1 * y + 2.0 * p2 * x
            return distorted_x, distorted_y, jacobian_xx, jacobian_xy, jacobian_yy, radius_squared

        x, y = x_distorted, y_distorted
        for _ in range(_LENS_INVERSION_STEPS):
            distorted_x, distorted_y, jacobian_xx, jacobian_xy, jacobian_yy, _ = distort(x, y)
            residual_x, residual_y = distorted_x - x_distorted, distorted_y - y_distorted
            determinant = jacobian_xx * jacobian_yy - jacobian_xy.square()
            determinant = torch.where(determinant.abs() < 1e-9, torch.full_like(determinant, 1e-9), determinant)
            x = x - (jacobian_yy * residual_x - jacobian_xy * residual_y) / determinant
            y = y - (jacobian_xx * residual_y - jacobian_xy * residual_x) / determinant
        distorted_x, distorted_y, _, _, _, radius_squared = distort(x, y)
        pinhole_error_px = torch.hypot((distorted_x - x_distorted) * fx, (distorted_y - y_distorted) * fy)
        pinhole_valid = (pinhole_error_px < _LENS_INVERSION_TOLERANCE_PX) & (
            radius_squared < column(CameraModelIndex.MAX_RADIUS_SQUARED)
        )
        pinhole_directions = F.normalize(torch.stack([x, y, torch.ones_like(x)], -1), dim=-1)

        polynomial = [
            camera_model[..., index, None]
            for index in range(CameraModelIndex.FW_POLY_0, CameraModelIndex.FW_POLY_5 + 1)
        ]
        offset_u = u - column(CameraModelIndex.CX)
        offset_v = v - column(CameraModelIndex.CY)
        image_radius = torch.hypot(offset_u, offset_v)
        azimuth = torch.atan2(offset_v, offset_u)

        def lens_radius(angle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            radius = torch.zeros_like(angle)
            slope = torch.zeros_like(angle)
            for coefficient in reversed(polynomial):
                slope = slope * angle + radius
                radius = radius * angle + coefficient
            return radius, slope

        linear = polynomial[1]
        ray_angle = image_radius / torch.where(linear.abs() < 1e-9, torch.ones_like(linear), linear)
        for _ in range(_LENS_INVERSION_STEPS):
            radius, slope = lens_radius(ray_angle)
            slope = torch.where(slope.abs() < 1e-9, torch.full_like(slope, 1e-9), slope)
            ray_angle = (ray_angle - (radius - image_radius) / slope).clamp(0.0, math.pi)
        ftheta_valid = (lens_radius(ray_angle)[0] - image_radius).abs() < _LENS_INVERSION_TOLERANCE_PX
        sine = ray_angle.sin()
        ftheta_directions = torch.stack([sine * azimuth.cos(), sine * azimuth.sin(), ray_angle.cos()], -1)

        is_ftheta = column(CameraModelIndex.IS_FTHETA) > 0.5
        directions = torch.where(is_ftheta[..., None], ftheta_directions, pinhole_directions)
        valid = torch.where(is_ftheta, ftheta_valid, pinhole_valid) & torch.isfinite(directions).all(-1)
        return torch.where(valid[..., None], directions, 0.0), valid
