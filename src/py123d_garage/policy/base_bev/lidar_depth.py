# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Dense perspective depth labels from LiDAR.

The sweeps from lidar_depth_horizon_us back to lidar_depth_future_horizon_us ahead are stacked in the anchor's BEV
frame, the static world from all of them and a moving agent only from the sweeps taken when the camera was, so its
points from other times do not smear across the image. The points go through the same camera poses and lenses as the
model's BEV queries (project_pillars' lens models), a depth buffer keeps the nearest point per label pixel, and a pixel
much farther than the nearest point around it is dropped: the LiDAR sits higher than the cameras and the stacked sweeps
come from other places, so background points show through gaps in the foreground. Pixels without a return, such as the
sky, stay 0, which the depth loss leaves out.

The per-point work runs in numba, one pass per sweep from the decoded points to the depth buffer without an array in
between: a store build labels millions of points per sample, and many workers share a socket's cache and memory.
"""

from __future__ import annotations

import jaxtyping as jt
import numba
import numpy as np
import numpy.typing as npt
import torch
from py123d.api import SceneAPI
from py123d.datatypes import LidarID
from py123d.geometry import BoundingBoxSE2Index, PoseSE2
from py123d.geometry.transform import abs_to_rel_se2, abs_to_rel_se2_array

from py123d_garage.config.schema.policy.base_bev_config import BevPolicyConfig
from py123d_garage.policy.base_bev.features import CameraFrame, CameraModelIndex, build_camera_geometry
from py123d_garage.py123d_help.scene_readers import anchor_ego_state_se3
from py123d_garage.py123d_help.scene_readers.ego_state import interpolate_ego_se2_at
from py123d_garage.py123d_help.scene_readers.sweep_positions import sweep_positions

# Margin around the ego box inside which returns are the ego's own body, in meters.
_EGO_MARGIN_M = 0.3
# The LiDARs a label reads, the merged one first.
_LIDARS = (LidarID.LIDAR_MERGED, LidarID.LIDAR_TOP)
# How far a sweep's time may lie outside the recorded ego states and still take the boundary pose.
_EGO_BOUNDARY_TOLERANCE_US = 100_000
# No reach along the ego box: the ego returns are removed per sweep in that sweep's own frame.
_NO_REACH = np.zeros(1)
# Nearest depth along the optical axis a projected point may have, as project_pillars takes it.
_MIN_DEPTH_M = 1e-6
# The box columns the kernels read, in BoundingBoxSE2Index order.
_BOX_COLUMNS = (
    BoundingBoxSE2Index.X,
    BoundingBoxSE2Index.Y,
    BoundingBoxSE2Index.YAW,
    BoundingBoxSE2Index.LENGTH,
    BoundingBoxSE2Index.WIDTH,
)


def lidar_depth_m(
    scene_api: SceneAPI,
    frame_rows: list[list[CameraFrame]],
    config: BevPolicyConfig,
    box_array: jt.Float64[npt.NDArray[np.float64], "num_boxes 5"],
    box_speeds: jt.Float64[npt.NDArray[np.float64], " num_boxes"],
) -> jt.Float[torch.Tensor, "height width"]:
    """
    The depth of every label pixel of the stitched image from the stacked LiDAR sweeps.

    Args:
        scene_api: scene anchored at the current frame.
        frame_rows: the frames of every row of the stitched image, from camera_frame_rows.
        config: BEV policy config.
        box_array: the anchor's boxes (x, y, yaw, length, width) in the ego frame.
        box_speeds: their signed speeds along their headings.

    Returns:
        the depth along each camera's optical axis in meters, frames stacked and views side by side like the camera
        feature; 0 where no kept return lands.

    Raises:
        ValueError: if the label grid does not split into whole tiles.
    """
    depth_config = config.depth_config
    camera_config = config.camera_config
    height = camera_config.image_height // depth_config.perspective_downsample_factor
    width = camera_config.image_width // depth_config.perspective_downsample_factor
    num_rows, num_views = len(frame_rows), len(frame_rows[0])
    if height % num_rows or width % num_views:
        raise ValueError(f"the {height} x {width} depth label does not split into {num_rows} x {num_views} tiles.")
    tile_height, tile_width = height // num_rows, width // num_views
    camera_from_bev, camera_model = build_camera_geometry(scene_api, frame_rows, config)

    ego_state = anchor_ego_state_se3(scene_api)
    # The ego's box in its own rear-axle frame, the same at every time.
    ego_box = ego_state.bounding_box_se2.array.copy()
    ego_box[BoundingBoxSE2Index.SE2] = abs_to_rel_se2_array(
        origin=ego_state.rear_axle_se2,
        pose_se2_array=ego_box[None, BoundingBoxSE2Index.SE2],
    )[0]
    ego_frames = _box_frames(ego_box[None, list(_BOX_COLUMNS)], _EGO_MARGIN_M, _NO_REACH)
    anchor_us = ego_state.timestamp.time_us
    lidar_id, sweeps = _sweep_plan(
        scene_api,
        anchor_us,
        depth_config.lidar_depth_horizon_us,
        depth_config.lidar_depth_future_horizon_us,
        depth_config.lidar_depth_interval_us,
    )
    if not sweeps:
        raise ValueError(f"scene {scene_api.scene_uuid} of log {scene_api.log_name} has no LiDAR for its depth label.")
    # The points are in the rear-axle frame; the BEV frame counts heights from the ground.
    metadata = ego_state.metadata
    ground_offset_m = np.float32(metadata.rear_axle_to_center_vertical - metadata.half_height)

    moving = np.abs(box_speeds) > depth_config.lidar_depth_moving_speed_mps
    moving_boxes = np.ascontiguousarray(box_array[moving][:, list(_BOX_COLUMNS)], dtype=np.float64)
    moving_speeds = np.ascontiguousarray(box_speeds[moving], dtype=np.float64)

    num_tiles = num_rows * num_views
    poses = np.asarray(camera_from_bev.reshape(num_tiles, 4, 4).double(), dtype=np.float64)
    rotations = np.ascontiguousarray(poses[:, :3, :3])
    translations = np.ascontiguousarray(poses[:, :3, 3])
    lenses = np.stack([_lens(camera_model[row, view]) for row in range(num_rows) for view in range(num_views)])
    frame_times_us = np.array([frame.timestamp.time_us for frames in frame_rows for frame in frames], dtype=np.int64)
    nearest = np.full((num_tiles, tile_height * tile_width), np.inf, dtype=np.float32)
    for time_us, pose in sweeps:
        # A moving agent's points of a sweep at time t lie behind its anchor box by its speed times the time to the
        # anchor.
        reach = moving_speeds * ((anchor_us - time_us) / 1e6)
        if pose is None:
            cosine, sine, shift_x, shift_y = 1.0, 0.0, 0.0, 0.0
        else:
            sweep_in_anchor = abs_to_rel_se2(ego_state.rear_axle_se2, PoseSE2.from_array(pose))
            cosine, sine = float(np.cos(sweep_in_anchor.yaw)), float(np.sin(sweep_in_anchor.yaw))
            shift_x, shift_y = float(sweep_in_anchor.x), float(sweep_in_anchor.y)
        points = sweep_positions(scene_api, lidar_id, time_us)
        if points is None:
            raise ValueError(f"log {scene_api.log_name} has no {lidar_id.name} sweep at {time_us} us.")
        _accumulate_sweep(
            points,
            ego_frames,
            pose is not None,
            cosine,
            sine,
            shift_x,
            shift_y,
            ground_offset_m,
            _box_frames(moving_boxes, depth_config.lidar_depth_box_margin_m, reach),
            reach,
            time_us,
            frame_times_us,
            depth_config.lidar_depth_time_tolerance_us,
            rotations,
            translations,
            lenses,
            tile_height,
            tile_width,
            nearest,
        )
    label = _unoccluded_canvas(
        nearest,
        num_rows,
        num_views,
        tile_height,
        tile_width,
        depth_config.lidar_depth_occlusion_window_px // 2,
        depth_config.lidar_depth_occlusion_tolerance,
    )
    return torch.from_numpy(label)  # pyright: ignore[reportUnknownMemberType]


def _sweep_plan(
    scene_api: SceneAPI,
    anchor_us: int,
    horizon_us: int,
    future_horizon_us: int,
    interval_us: int | None,
) -> tuple[LidarID, list[tuple[int, npt.NDArray[np.float64] | None]]]:
    """
    The recorded sweeps from horizon_us before the anchor to future_horizon_us after it, with the ego's rear-axle pose
    at each, by which its points move into the anchor's frame.

    Every interval_us one sweep within half an interval of its time, or every recorded sweep with None; a time past the
    recording, or past the recorded ego states, has none.

    Args:
        scene_api: scene anchored at the current frame.
        anchor_us: the anchor time.
        horizon_us: how far back the sweeps reach.
        future_horizon_us: how far ahead they reach.
        interval_us: their spacing; None takes every recorded sweep.

    Returns:
        the LiDAR, and (time in us, (x, y, yaw) of the ego then) per sweep, the one nearest the anchor first; the pose
        is None for a sweep at the anchor time itself, which does not move.
    """
    lidar_id, recorded_us = _recorded_sweep_times(scene_api)
    if not len(recorded_us):
        return lidar_id, []
    anchor_index = int(np.argmin(np.abs(recorded_us - anchor_us)))
    sweep_anchor_us = int(recorded_us[anchor_index])
    if interval_us is None:
        window = (recorded_us >= sweep_anchor_us - horizon_us) & (recorded_us <= sweep_anchor_us + future_horizon_us)
        times_us = [sweep_anchor_us, *(int(time_us) for time_us in recorded_us[window] if time_us != sweep_anchor_us)]
    else:
        times_us = [sweep_anchor_us]
        offsets_us = [
            *range(-interval_us, -horizon_us - 1, -interval_us),
            *range(interval_us, future_horizon_us + 1, interval_us),
        ]
        for offset_us in offsets_us:
            target_us = sweep_anchor_us + offset_us
            nearest = int(recorded_us[int(np.argmin(np.abs(recorded_us - target_us)))])
            if abs(nearest - target_us) <= interval_us // 2 and nearest not in times_us:
                times_us.append(nearest)
    poses = _ego_poses(scene_api, [time_us for time_us in times_us if time_us != anchor_us])
    return lidar_id, [
        (time_us, None if time_us == anchor_us else poses[time_us])
        for time_us in times_us
        if time_us == anchor_us or time_us in poses
    ]


def _ego_poses(scene_api: SceneAPI, times_us: list[int]) -> dict[int, npt.NDArray[np.float64]]:
    """
    The ego's rear-axle SE2 pose at each time the recorded ego states cover.

    Args:
        scene_api: the scene.
        times_us: the times.

    Returns:
        (x, y, yaw) by time; a time past the recorded ego states, at the log's end, has none.
    """
    if not times_us:
        return {}
    try:
        poses = interpolate_ego_se2_at(
            scene_api,
            np.array(times_us, dtype=np.int64),
            boundary_tolerance_us=_EGO_BOUNDARY_TOLERANCE_US,
        )
        return dict(zip(times_us, poses, strict=True))
    except ValueError:
        # Some time lies past the recorded ego states: each time on its own, keeping those that have a pose.
        single = {time_us: _ego_pose(scene_api, time_us) for time_us in times_us}
        return {time_us: pose for time_us, pose in single.items() if pose is not None}


def _ego_pose(scene_api: SceneAPI, time_us: int) -> npt.NDArray[np.float64] | None:
    """
    The ego's rear-axle SE2 pose at one time.

    Args:
        scene_api: the scene.
        time_us: the time.

    Returns:
        (x, y, yaw), or None past the recorded ego states.
    """
    try:
        return interpolate_ego_se2_at(
            scene_api,
            np.array([time_us], dtype=np.int64),
            boundary_tolerance_us=_EGO_BOUNDARY_TOLERANCE_US,
        )[0]
    except ValueError:
        return None


def _recorded_sweep_times(scene_api: SceneAPI) -> tuple[LidarID, npt.NDArray[np.int64]]:
    """
    The times of every recorded sweep of the scene, history included, of the merged LiDAR or else the top one.

    Args:
        scene_api: the scene.

    Returns:
        the LiDAR and its sweep times, sorted; no times without a LiDAR.
    """
    for lidar_id in _LIDARS:
        timestamps = scene_api.get_all_lidar_timestamps(lidar_id, include_history=True)
        if timestamps:
            return lidar_id, np.sort(np.array([timestamp.time_us for timestamp in timestamps], dtype=np.int64))
    return _LIDARS[0], np.zeros(0, dtype=np.int64)


def _lens(camera_model: jt.Float[torch.Tensor, " parameters"]) -> jt.Float64[npt.NDArray[np.float64], " 20"]:
    """
    One camera's lens in the column order the projection kernel reads.

    Args:
        camera_model: the lens, columns by CameraModelIndex.

    Returns:
        is f-theta, width, height, cx, cy, fx, fy, skew, k1, k2, p1, p2, k3, the f-theta polynomial's six coefficients
        and the largest normalized radius squared.
    """
    columns = [
        CameraModelIndex.IS_FTHETA,
        CameraModelIndex.WIDTH,
        CameraModelIndex.HEIGHT,
        CameraModelIndex.CX,
        CameraModelIndex.CY,
        CameraModelIndex.FX,
        CameraModelIndex.FY,
        CameraModelIndex.SKEW,
        CameraModelIndex.K1,
        CameraModelIndex.K2,
        CameraModelIndex.P1,
        CameraModelIndex.P2,
        CameraModelIndex.K3,
        CameraModelIndex.FW_POLY_0,
        CameraModelIndex.FW_POLY_1,
        CameraModelIndex.FW_POLY_2,
        CameraModelIndex.FW_POLY_3,
        CameraModelIndex.FW_POLY_4,
        CameraModelIndex.FW_POLY_5,
        CameraModelIndex.MAX_RADIUS_SQUARED,
    ]
    return np.ascontiguousarray(np.asarray(camera_model[columns].double(), dtype=np.float64))


def _box_frames(
    boxes: npt.NDArray[np.float64],
    margin_m: float,
    reach: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    Each box as the kernel tests a point against it, for one sweep.

    Args:
        boxes: (x, y, yaw, length, width) per box.
        margin_m: growth of every side.
        reach: the sweep's reach along each box's heading, see _in_any_box.

    Returns:
        (x, y, cos yaw, sin yaw, half length, half width, the squared radius around the center that holds the box's
        region at this sweep) per box.
    """
    half_lengths = boxes[:, 3] / 2.0 + margin_m
    half_widths = boxes[:, 4] / 2.0 + margin_m
    reached = half_lengths + np.abs(np.asarray(reach, dtype=np.float64).reshape(-1))
    return np.ascontiguousarray(
        np.stack(
            [
                boxes[:, 0],
                boxes[:, 1],
                np.cos(boxes[:, 2]),
                np.sin(boxes[:, 2]),
                half_lengths,
                half_widths,
                reached * reached + half_widths * half_widths,
            ],
            axis=1,
        ),
    )


@numba.njit(cache=True)
def _in_any_box(
    x: float,
    y: float,
    frames: npt.NDArray[np.float64],
    reach: npt.NDArray[np.float64],
) -> bool:  # pragma: no cover - compiled
    """
    Whether a point lies inside any box at every height, each grown by its margin and by the sweep's reach along its
    heading: behind the box where the reach is positive, ahead of it where negative.

    Args:
        x: the point's x in the boxes' frame.
        y: its y.
        frames: the boxes, from _box_frames.
        reach: the sweep's reach per box.

    Returns:
        whether the point is inside a box's region.
    """
    for box in range(frames.shape[0]):
        offset_x = x - frames[box, 0]
        offset_y = y - frames[box, 1]
        if offset_x * offset_x + offset_y * offset_y > frames[box, 6]:
            continue
        along = offset_x * frames[box, 2] + offset_y * frames[box, 3]
        across = -offset_x * frames[box, 3] + offset_y * frames[box, 2]
        box_reach = reach[box]
        if (
            along >= -frames[box, 4] - max(box_reach, 0.0)
            and along <= frames[box, 4] + max(-box_reach, 0.0)
            and abs(across) <= frames[box, 5]
        ):
            return True
    return False


@numba.njit(cache=True)
def _accumulate_sweep(
    points: npt.NDArray[np.float32],
    ego_frames: npt.NDArray[np.float64],
    moves: bool,
    cosine: float,
    sine: float,
    shift_x: float,
    shift_y: float,
    ground_offset_m: np.float32,
    moving_frames: npt.NDArray[np.float64],
    reach: npt.NDArray[np.float64],
    sweep_time_us: int,
    frame_times_us: npt.NDArray[np.int64],
    tolerance_us: int,
    rotations: npt.NDArray[np.float64],
    translations: npt.NDArray[np.float64],
    lenses: npt.NDArray[np.float64],
    tile_height: int,
    tile_width: int,
    nearest: npt.NDArray[np.float32],
) -> None:  # pragma: no cover - compiled
    """
    Puts one sweep's points into the depth buffer of every camera tile, through project_pillars' lens models, in one
    pass: a point of the ego's own body is dropped, the rest move into the anchor's BEV frame, and a point in a moving
    agent's region counts only for the tiles captured near the sweep's time.

    Args:
        points: the sweep's (x, y, z) in the rear-axle frame at its time.
        ego_frames: the ego's box in its own frame, from _box_frames; no boxes keeps every point.
        moves: whether the sweep lies at another time than the anchor.
        cosine: cosine of the sweep's yaw in the anchor's frame.
        sine: its sine.
        shift_x: the sweep's x in the anchor's frame.
        shift_y: its y.
        ground_offset_m: height of the rear axle above the ground.
        moving_frames: the moving agents' anchor boxes, from _box_frames.
        reach: the sweep's reach along each moving box's heading.
        sweep_time_us: the sweep's time.
        frame_times_us: each tile's capture time.
        tolerance_us: how far a moving agent's point's sweep may lie from a tile's time.
        rotations: each tile's camera-from-BEV rotation.
        translations: each tile's camera-from-BEV translation.
        lenses: each tile's lens in _lens' column order.
        tile_height: label rows of a tile.
        tile_width: label columns of a tile.
        nearest: the nearest kept depth along the optical axis per tile and pixel, row by row, inf without a point;
            updated in place.
    """
    num_tiles = rotations.shape[0]
    has_moving = moving_frames.shape[0] > 0
    for index in range(points.shape[0]):
        x = points[index, 0]
        y = points[index, 1]
        # Each sweep's ego returns lie in the ego box at its own time; moved first, a past or future sweep's would land
        # on the driven lane and hide the road.
        if _in_any_box(np.float64(x), np.float64(y), ego_frames, _NO_REACH):
            continue
        if moves:
            # In float32 like the stored sweeps, so the result does not depend on where a sweep is moved.
            px = np.float64(np.float32(np.float64(x) * cosine - np.float64(y) * sine + shift_x))
            py = np.float64(np.float32(np.float64(x) * sine + np.float64(y) * cosine + shift_y))
        else:
            px = np.float64(x)
            py = np.float64(y)
        pz = np.float64(np.float32(points[index, 2] - ground_offset_m))
        # 0 not tested yet, 1 static, 2 in a moving agent's region.
        moving = 0 if has_moving else 1
        for tile in range(num_tiles):
            depth = (
                rotations[tile, 2, 0] * px
                + rotations[tile, 2, 1] * py
                + rotations[tile, 2, 2] * pz
                + translations[tile, 2]
            )
            if depth <= _MIN_DEPTH_M:
                continue
            x_camera = (
                rotations[tile, 0, 0] * px
                + rotations[tile, 0, 1] * py
                + rotations[tile, 0, 2] * pz
                + translations[tile, 0]
            )
            y_camera = (
                rotations[tile, 1, 0] * px
                + rotations[tile, 1, 1] * py
                + rotations[tile, 1, 2] * pz
                + translations[tile, 1]
            )
            x_normalized = x_camera / depth
            y_normalized = y_camera / depth
            radius_squared = x_normalized * x_normalized + y_normalized * y_normalized
            if not radius_squared < lenses[tile, 19]:
                continue
            width, height = lenses[tile, 1], lenses[tile, 2]
            if lenses[tile, 0] > 0.5:
                # The image radius along the direction (x, y) / rho of the ray's azimuth, without its angle.
                rho = np.sqrt(x_camera * x_camera + y_camera * y_camera)
                ray_angle = np.arctan2(rho, depth)
                image_radius = 0.0
                for coefficient in range(18, 12, -1):
                    image_radius = image_radius * ray_angle + lenses[tile, coefficient]
                if rho > 0.0:
                    u = image_radius * (x_camera / rho) + lenses[tile, 3]
                    v = image_radius * (y_camera / rho) + lenses[tile, 4]
                else:
                    u = image_radius + lenses[tile, 3]
                    v = lenses[tile, 4]
            else:
                lens = lenses[tile]
                k1, k2, p1, p2, k3 = lens[8], lens[9], lens[10], lens[11], lens[12]
                radial = 1.0 + radius_squared * (k1 + radius_squared * (k2 + radius_squared * k3))
                x_distorted = (
                    x_normalized * radial
                    + 2.0 * p1 * x_normalized * y_normalized
                    + p2 * (radius_squared + 2.0 * x_normalized * x_normalized)
                )
                y_distorted = (
                    y_normalized * radial
                    + p1 * (radius_squared + 2.0 * y_normalized * y_normalized)
                    + 2.0 * p2 * x_normalized * y_normalized
                )
                u = lens[5] * x_distorted + lens[7] * y_distorted + lens[3]
                v = lens[6] * y_distorted + lens[4]
            if not (u >= 0.0 and u < width and v >= 0.0 and v < height):
                continue
            # Only a point a camera sees is tested against the moving agents, once for all tiles.
            if moving == 0:
                moving = 2 if _in_any_box(px, py, moving_frames, reach) else 1
            if moving == 2 and abs(sweep_time_us - frame_times_us[tile]) > tolerance_us:
                continue
            # Normalized locations count from the first pixel's outer edge, as project_pillars gives them.
            column = min(max(int((u + 0.5) / width * tile_width), 0), tile_width - 1)
            row = min(max(int((v + 0.5) / height * tile_height), 0), tile_height - 1)
            cell = row * tile_width + column
            if depth < nearest[tile, cell]:
                nearest[tile, cell] = depth


@numba.njit(cache=True)
def _unoccluded_canvas(
    nearest: npt.NDArray[np.float32],
    num_rows: int,
    num_views: int,
    tile_height: int,
    tile_width: int,
    half_window: int,
    tolerance: float,
) -> npt.NDArray[np.float32]:  # pragma: no cover - compiled
    """
    The stitched depth label: each tile's nearest returns, without those much farther than the nearest return in their
    window, which see through a gap in the foreground.

    Args:
        nearest: the nearest depth per tile and pixel, inf without a return; tiles row by row of the canvas.
        num_rows: canvas rows.
        num_views: tiles side by side.
        tile_height: label rows of a tile.
        tile_width: label columns of a tile.
        half_window: half the side of the window, in label pixels.
        tolerance: the share by which a return may lie farther than its window's nearest.

    Returns:
        the depth per canvas label pixel in meters; 0 without a kept return.
    """
    label = np.zeros((num_rows * tile_height, num_views * tile_width), dtype=np.float32)
    for tile in range(num_rows * num_views):
        top = (tile // num_views) * tile_height
        left = (tile % num_views) * tile_width
        for row in range(tile_height):
            for column in range(tile_width):
                depth = nearest[tile, row * tile_width + column]
                if not np.isfinite(depth):
                    continue
                window_min = depth
                for window_row in range(max(row - half_window, 0), min(row + half_window + 1, tile_height)):
                    for window_column in range(
                        max(column - half_window, 0),
                        min(column + half_window + 1, tile_width),
                    ):
                        window_min = min(window_min, nearest[tile, window_row * tile_width + window_column])
                if depth <= window_min * (1.0 + tolerance):
                    label[top + row, left + column] = depth
    return label
