# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Ego poses, interpolated and sampled around an origin timestamp."""

from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from py123d.api import SceneAPI
from py123d.datatypes import BaseCameraMetadata, CameraID, EgoStateSE3, ModalityType, Timestamp
from py123d.geometry import EulerAnglesIndex, Point2DIndex, PoseSE2Index, PoseSE3, PoseSE3Index
from py123d.geometry.transform import (
    abs_to_rel_se2_array,
)
from py123d.geometry.utils.rotation_utils import (
    get_euler_array_from_quaternion_array,
    get_rotation_matrices_from_quaternion_array,
    multiply_quaternion_arrays,
    slerp_quaternion_arrays,
)

from py123d_garage.datatypes.numerics import NonNegativeInt, PositiveInt
from py123d_garage.datatypes.trajectory import (
    TrajectorySE2,
    TrajectoryXY,
)

# The front center camera of a rig, as a pinhole or an f-theta camera.
_FRONT_CAMERA_IDS = (CameraID.PCAM_F0, CameraID.FTCAM_F0)
# Logged ego states this far around the anchor time are read to interpolate between; ego tracks are 10 Hz or faster.
_ANCHOR_EGO_WINDOW_US = 250_000
# How far past a label grid the state closing a hole of the logged states is searched.
_EGO_HOLE_SEARCH_US = 120_000_000


def anchor_timestamp_us(scene_api: SceneAPI) -> int | None:
    """
    The time the scene is anchored at: the moment its current front camera image shows.

    A policy reads the image as "now", so the ego pose, the labels and every other frame are placed at the image's
    time rather than at the sync row's, which a recording may set tens of milliseconds apart.

    Args:
        scene_api: scene interface at the current frame.

    Returns:
        the front camera frame's timestamp plus its camera's time offset; None without a front camera frame.
    """
    for camera_id in _FRONT_CAMERA_IDS:
        # The front camera's metadata alone: every camera's would read each camera file's footer once per log.
        metadata = scene_api.get_modality_metadata(ModalityType.CAMERA, camera_id)
        if not isinstance(metadata, BaseCameraMetadata):
            continue
        # A log-backed scene reads the timestamp column alone; get_camera_at_iteration would decode the frame. The
        # training dataset serves such scenes behind a handle, so the reader is looked up by name, not by class.
        read_column = getattr(scene_api, "get_modality_column_at_iteration", None)
        if read_column is not None:
            timestamp_us = read_column(0, "timestamp_us", ModalityType.CAMERA, camera_id)
        else:
            camera = scene_api.get_camera_at_iteration(0, camera_id)
            timestamp_us = None if camera is None else camera.timestamp.time_us
        if timestamp_us is not None:
            return int(timestamp_us) + metadata.time_offset_us
    return None


def anchor_ego_state_se3(scene_api: SceneAPI) -> EgoStateSE3:
    """
    The ego state at the scene's anchor time, interpolated between the logged states around it.

    Every reader takes the ego pose and the anchor time from here, so features, labels and geometry share one frame.
    The velocity and acceleration are the current sync row's; they are not interpolated.

    Args:
        scene_api: scene interface at the current frame.

    Returns:
        the ego state stamped with the anchor time. It is the current sync row's state when the scene has no front
        camera frame or that state already lies at the anchor time, and the nearest logged pose when the anchor
        time lies past the logged states.
    """
    ego_state_se3 = scene_api.get_ego_state_se3_at_iteration(0)
    assert ego_state_se3 is not None, "Ego state should be available at the anchor!"
    anchor_us = anchor_timestamp_us(scene_api)
    if anchor_us is None or anchor_us == ego_state_se3.timestamp.time_us:
        return ego_state_se3
    timestamps_us, imu_se3_array = scene_api.get_ego_imu_se3_between_timestamps(
        anchor_us - _ANCHOR_EGO_WINDOW_US,
        anchor_us + _ANCHOR_EGO_WINDOW_US,
        inclusive="both",
    )
    if len(timestamps_us) == 0:
        return ego_state_se3
    upper = int(np.clip(np.searchsorted(timestamps_us, anchor_us, side="right"), 1, max(len(timestamps_us) - 1, 1)))
    lower = upper - 1
    if len(timestamps_us) == 1 or not timestamps_us[lower] <= anchor_us <= timestamps_us[upper]:
        imu_se3 = imu_se3_array[int(np.abs(timestamps_us - anchor_us).argmin())]
    else:
        span_us = float(timestamps_us[upper] - timestamps_us[lower])
        ratio = (anchor_us - timestamps_us[lower]) / span_us if span_us > 0 else 0.0
        imu_se3 = np.empty(len(PoseSE3Index), dtype=np.float64)
        imu_se3[PoseSE3Index.XYZ] = (
            imu_se3_array[lower, PoseSE3Index.XYZ]
            + (imu_se3_array[upper, PoseSE3Index.XYZ] - imu_se3_array[lower, PoseSE3Index.XYZ]) * ratio
        )
        imu_se3[PoseSE3Index.QUATERNION] = slerp_quaternion_arrays(
            imu_se3_array[lower, PoseSE3Index.QUATERNION],
            imu_se3_array[upper, PoseSE3Index.QUATERNION],
            np.array(ratio),
        )
    return EgoStateSE3.from_imu(
        imu_se3=PoseSE3.from_list(imu_se3.tolist()),
        metadata=ego_state_se3.metadata,
        timestamp=Timestamp.from_us(anchor_us),
        dynamic_state_se3=ego_state_se3.dynamic_state_se3,
        tire_steering_angle=ego_state_se3.tire_steering_angle or 0.0,
    )


def interpolate_ego_se2_at(
    scene_api: SceneAPI,
    timestamps_us: jt.Int64[npt.NDArray[np.int64], " num_poses"],
    interpolation_margin_us: NonNegativeInt = 500_000,
    boundary_tolerance_us: NonNegativeInt = 0,
) -> jt.Float64[npt.NDArray[np.float64], "num_poses 3"]:
    """
    Ego rear-axle SE2 poses interpolated at the given timestamps from the recorded states.

    Args:
        scene_api: scene interface providing the recorded ego states.
        timestamps_us: absolute timestamps to interpolate at, in any order.
        interpolation_margin_us: extra window of recorded states loaded on both sides
            so the boundary timestamps can be interpolated, defaults to 500_000.
        boundary_tolerance_us: how far a timestamp may fall outside the recorded ego range and still clamp to
            the boundary pose instead of raising; 0 is strict.

    Returns:
        interpolated (x, y, yaw) poses, one per timestamp.

    Raises:
        ValueError: if fewer than two ego states cover the requested range, or a
            timestamp falls outside it by more than the boundary tolerance.
    """
    window_start_us = int(timestamps_us.min()) - interpolation_margin_us
    window_end_us = int(timestamps_us.max()) + interpolation_margin_us
    poses_se2: list[npt.NDArray[np.float64]] = []
    ego_timestamps_us: list[int] = []
    for ego_state_se3 in scene_api.get_modality_between_timestamps(  # pyright: ignore[reportUnknownMemberType]
        start_timestamp=window_start_us,
        end_timestamp=window_end_us,
        modality_type="ego_state_se3",
        inclusive="both",
    ):
        assert isinstance(ego_state_se3, EgoStateSE3), f"Expected EgoStateSE3, got {type(ego_state_se3)}"
        poses_se2.append(ego_state_se3.rear_axle_se2.array)
        ego_timestamps_us.append(ego_state_se3.timestamp.time_us)
    if len(poses_se2) < 2:
        raise ValueError(
            f"scene {scene_api.scene_uuid} of log {scene_api.log_name} records "
            f"{len(poses_se2)} ego states in [{window_start_us}, {window_end_us}] µs; "
            "interpolation needs at least two.",
        )
    trajectory = TrajectorySE2(
        pose_se2_array=np.array(poses_se2, dtype=np.float64),
        timestamps_us=np.array(ego_timestamps_us, dtype=np.int64),
    )
    return trajectory.interpolate(timestamps_us, boundary_tolerance_us=boundary_tolerance_us)


def fit_speed_at_anchor(
    times_s: jt.Float64[npt.NDArray[np.float64], " num_poses"],
    xy: jt.Float64[npt.NDArray[np.float64], "num_poses 2"],
) -> float:
    """
    Speed at time 0 of a quadratic fitted to positions sampled at times up to 0.

    A quadratic is exact under constant acceleration, so unlike a straight line it does not lag behind the anchor
    while the car accelerates or brakes.

    Args:
        times_s: sampling times relative to the anchor, at most 0, at least three distinct values.
        xy: the positions at those times.

    Returns:
        the unsigned speed at the anchor in m/s.
    """
    design = np.stack([np.ones_like(times_s), times_s, times_s**2], axis=1)
    coefficients = np.linalg.lstsq(design, xy, rcond=None)[0]
    return float(np.linalg.norm(coefficients[1]))


def read_speed_from_poses(scene_api: SceneAPI, window_us: PositiveInt) -> float | None:
    """
    The anchor's speed fitted to the recorded ego poses of the past window, independent of the logged velocity.

    Args:
        scene_api: scene interface anchored at the current frame.
        window_us: how far back the fitted poses reach.

    Returns:
        the unsigned speed at the anchor in m/s, or None when fewer than three recorded poses fall in the window.
    """
    anchor_us = anchor_ego_state_se3(scene_api).timestamp.time_us
    trajectory = logged_rear_axle_se2(scene_api, anchor_us - window_us, anchor_us)
    if len(trajectory.timestamps_us) < 3:
        return None
    times_s = (trajectory.timestamps_us - anchor_us).astype(np.float64) / 1e6
    return fit_speed_at_anchor(times_s, trajectory.pose_se2_array[:, : len(Point2DIndex)])


def logged_rear_axle_se2(
    scene_api: SceneAPI,
    start_timestamp_us: int,
    end_timestamp_us: int,
) -> TrajectorySE2:
    """
    The recorded ego rear-axle poses with timestamps inside the window, as SE2.

    Args:
        scene_api: API providing access to the logged ego states.
        start_timestamp_us: first timestamp of the window, inclusive.
        end_timestamp_us: last timestamp of the window, inclusive.

    Returns:
        the recorded poses in the window, oldest first.
    """
    ego_metadata = scene_api.get_ego_state_se3_metadata()
    assert ego_metadata is not None, "The scene has no ego state metadata"
    # Array read: the Arrow scene reads whole columns, ~20x faster than building one EgoStateSE3 per state.
    timestamps_us, imu_se3_array = scene_api.get_ego_imu_se3_between_timestamps(
        start_timestamp_us,
        end_timestamp_us,
        inclusive="both",
    )

    rear_axle_in_imu_se3 = ego_metadata.rear_axle_to_imu_se3.array
    imu_rotations = get_rotation_matrices_from_quaternion_array(imu_se3_array[:, PoseSE3Index.QUATERNION])
    rear_axle_xyz = (
        np.einsum("nij,j->ni", imu_rotations, rear_axle_in_imu_se3[PoseSE3Index.XYZ])
        + imu_se3_array[:, PoseSE3Index.XYZ]
    )
    rear_axle_quaternions = multiply_quaternion_arrays(
        imu_se3_array[:, PoseSE3Index.QUATERNION],
        rear_axle_in_imu_se3[PoseSE3Index.QUATERNION],
    )
    rear_axle_se2_array = np.empty((len(timestamps_us), len(PoseSE2Index)), dtype=np.float64)
    rear_axle_se2_array[:, PoseSE2Index.XY] = rear_axle_xyz[:, :2]
    rear_axle_euler_angles = get_euler_array_from_quaternion_array(rear_axle_quaternions)
    rear_axle_se2_array[:, PoseSE2Index.YAW] = rear_axle_euler_angles[:, EulerAnglesIndex.YAW]
    return TrajectorySE2(
        pose_se2_array=rear_axle_se2_array,
        timestamps_us=timestamps_us,
    )


class MissingEgoStatesError(ValueError):
    """The logged ego states do not cover a requested time grid, so the scene has no label there."""


def sample_ego_se2(
    scene_api: SceneAPI,
    offsets_us: list[PositiveInt],
    relative_to_anchor: bool = False,
    interpolation_margin_us: NonNegativeInt = 500_000,
) -> TrajectorySE2:
    """
    Loads the logged ego poses and resamples them onto the given grid.

    Args:
        scene_api: API providing access to the logged ego states.
        offsets_us: times past the anchor the returned trajectory holds a pose at.
        relative_to_anchor: if True, return poses relative to the anchor pose, defaults to False.
        interpolation_margin_us: extra horizon of logged states to load so the final
            pose can be interpolated, defaults to 500_000.

    Returns:
        future ego trajectory resampled to the target grid, as SE2.
    """

    initial_ego_state_se3 = anchor_ego_state_se3(scene_api)

    initial_timestamp_us = initial_ego_state_se3.timestamp.time_us
    full_trajectory = logged_rear_axle_se2(
        scene_api,
        initial_timestamp_us,
        initial_timestamp_us + offsets_us[-1] + interpolation_margin_us,
    )
    sampling_timestamps_us = initial_timestamp_us + np.array(offsets_us, dtype=np.int64)
    if len(full_trajectory.timestamps_us) and full_trajectory.timestamps_us[-1] < sampling_timestamps_us[-1]:
        # The grid ends inside a hole of the logged states: read on to the state that closes the hole, so the
        # poses inside it are interpolated like those of a hole the window spans.
        beyond = logged_rear_axle_se2(
            scene_api,
            int(full_trajectory.timestamps_us[-1]) + 1,
            int(sampling_timestamps_us[-1]) + _EGO_HOLE_SEARCH_US,
        )
        full_trajectory = TrajectorySE2(
            pose_se2_array=np.concatenate([full_trajectory.pose_se2_array, beyond.pose_se2_array[:1]]),
            timestamps_us=np.concatenate([full_trajectory.timestamps_us, beyond.timestamps_us[:1]]),
        )

    # Ego sampling jitter can leave the last recorded state up to one period short of the last grid point.
    ego_period_us = (
        int(np.median(np.diff(full_trajectory.timestamps_us))) if len(full_trajectory.timestamps_us) > 1 else 0
    )
    # A hole in the logged ego states can leave an end of the grid unrecorded.
    recorded_us = full_trajectory.timestamps_us
    if (
        len(recorded_us) == 0
        or sampling_timestamps_us[0] < recorded_us[0] - ego_period_us
        or sampling_timestamps_us[-1] > recorded_us[-1] + ego_period_us
    ):
        recorded = f"[{recorded_us[0]}, {recorded_us[-1]}]" if len(recorded_us) else "nothing"
        raise MissingEgoStatesError(
            f"the logged ego states cover {recorded} µs, the label grid needs "
            f"[{sampling_timestamps_us[0]}, {sampling_timestamps_us[-1]}] µs",
        )
    resampled_se2_array = full_trajectory.interpolate(
        sampling_timestamps_us,
        boundary_tolerance_us=ego_period_us,
    )

    if relative_to_anchor:
        resampled_se2_array = abs_to_rel_se2_array(
            origin=initial_ego_state_se3.rear_axle_se2,
            pose_se2_array=resampled_se2_array,
        )

    return TrajectorySE2(
        pose_se2_array=resampled_se2_array,
        timestamps_us=sampling_timestamps_us,
    )


def sample_ego_xy(
    scene_api: SceneAPI,
    offsets_us: list[PositiveInt],
    relative_to_anchor: bool = False,
    interpolation_margin_us: NonNegativeInt = 500_000,
) -> TrajectoryXY:
    """
    Loads the logged ego positions and resamples them onto the given grid.

    Args:
        scene_api: API providing access to the logged ego states.
        offsets_us: times past the anchor the returned trajectory holds a pose at.
        relative_to_anchor: if True, return positions relative to the anchor pose, defaults to False.
        interpolation_margin_us: extra horizon of logged states to load so the final
            position can be interpolated, defaults to 500_000.

    Returns:
        future ego trajectory resampled to the target grid, as xy.
    """
    trajectory = sample_ego_se2(
        scene_api=scene_api,
        offsets_us=offsets_us,
        relative_to_anchor=relative_to_anchor,
        interpolation_margin_us=interpolation_margin_us,
    )
    return TrajectoryXY(
        position_xy_array=trajectory.pose_se2_array[:, :2],
        timestamps_us=trajectory.timestamps_us,
    )
