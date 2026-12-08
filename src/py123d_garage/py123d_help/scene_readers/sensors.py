# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Camera frames and LiDAR sweeps: the recorded streams, read at the anchor or back through the past."""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from py123d.api import SceneAPI
from py123d.datatypes import CameraID, EgoStateSE3, LidarID
from py123d.datatypes.sensors.base_camera import BaseCameraMetadata
from py123d.geometry import PoseSE2
from py123d.geometry.transform import (
    abs_to_rel_se2,
    rel_to_abs_points_2d_array,
)

from py123d_garage.py123d_help.scene_readers.ego_state import anchor_ego_state_se3, interpolate_ego_se2_at
from py123d_garage.py123d_help.scene_readers.synchronization import (
    TimestampedSample,
    _sample_past_stream,
    past_offsets_us,
)


@runtime_checkable
class CameraFrame(TimestampedSample, Protocol):
    """The part of a recorded camera frame the garage reads."""

    @property
    def image(self) -> npt.NDArray[np.uint8]:
        """The recorded image."""
        ...

    @property
    def metadata(self) -> BaseCameraMetadata:
        """The camera the image was recorded with."""
        ...


@runtime_checkable
class LidarSweep(TimestampedSample, Protocol):
    """The part of a recorded LiDAR sweep the garage reads."""

    @property
    def xyz(self) -> jt.Float32[npt.NDArray[np.float32], "num_points 3"]:
        """The sweep's points in the sensor frame."""
        ...


# A sweep may be stamped this far past the last logged ego state and still take that state's pose.
_ANCHOR_SWEEP_TOLERANCE_US = 100_000


def lidar_at_timestamp(
    scene_api: SceneAPI,
    timestamp_us: int,
    criteria: Literal["nearest", "backward"] = "nearest",
) -> LidarSweep | None:
    """
    Reads the merged LiDAR matching a timestamp, falling back to the top LiDAR.

    Args:
        scene_api: the scene to read.
        timestamp_us: the target timestamp.
        criteria: how a recorded sweep is matched to the timestamp.

    Returns:
        the matching sweep, or None when neither LiDAR has one.
    """
    lidar = scene_api.get_lidar_at_timestamp(timestamp_us, LidarID.LIDAR_MERGED, criteria=criteria)
    if lidar is None:
        lidar = scene_api.get_lidar_at_timestamp(timestamp_us, LidarID.LIDAR_TOP, criteria=criteria)
    return lidar


def lidar_at_anchor(scene_api: SceneAPI) -> LidarSweep | None:
    """
    Reads the merged LiDAR of the anchor iteration, falling back to the top LiDAR.

    Args:
        scene_api: scene interface anchored at the current frame.

    Returns:
        the anchor sweep, or None when neither LiDAR recorded one.
    """
    lidar = scene_api.get_lidar_at_iteration(0, LidarID.LIDAR_MERGED)
    if lidar is None:
        lidar = scene_api.get_lidar_at_iteration(0, LidarID.LIDAR_TOP)
    return lidar


def sample_past_lidar(
    scene_api: SceneAPI,
    anchor_timestamp_us: int,
    horizon_us: int,
    interval_us: int | None,
) -> list[LidarSweep | None]:
    """
    The recorded LiDAR sweeps of one past window, nearest first.

    Args:
        scene_api: scene interface anchored at the current frame
        anchor_timestamp_us: recorded timestamp the window is measured back from
        horizon_us: how far back the oldest sweep reaches
        interval_us: spacing of the sweeps; a sweep may sit half an interval off

    Returns:
        one entry per sampled offset, None where the stream had not started yet

    Raises:
        ValueError: if the window is not a whole number of intervals, or the stream
            dropped out inside its recorded coverage
    """
    return _sample_past_stream(
        fetch=lambda timestamp_us, criteria: lidar_at_timestamp(scene_api, timestamp_us, criteria),
        anchor_timestamp_us=anchor_timestamp_us,
        past_offsets_us=past_offsets_us(horizon_us, interval_us),
        tolerance_us=(interval_us or 0) // 2,
        stream_description=f"LiDAR of scene {scene_api.scene_uuid} in log {scene_api.log_name}",
    )


def sample_lidar_stack(
    scene_api: SceneAPI,
    horizon_us: int,
    interval_us: int | None,
) -> list[LidarSweep]:
    """
    The anchor LiDAR sweep followed by the past sweeps the stream could serve, newest first.

    Args:
        scene_api: scene interface anchored at the current frame
        horizon_us: how far back the oldest sweep reaches
        interval_us: spacing of the sweeps; a sweep may sit half an interval off

    Returns:
        the anchor sweep first, then the served past sweeps from newest to oldest

    Raises:
        ValueError: if the anchor frame records no LiDAR
    """
    anchor = lidar_at_anchor(scene_api)
    if anchor is None:
        raise ValueError(
            f"scene {scene_api.scene_uuid} of log {scene_api.log_name} has no LiDAR at its anchor frame.",
        )
    past_sweeps = sample_past_lidar(scene_api, anchor.timestamp.time_us, horizon_us, interval_us)
    return [anchor, *(sweep for sweep in past_sweeps if sweep is not None)]


def sweep_in_anchor_frame(
    scene_api: SceneAPI,
    sweep: LidarSweep,
    anchor_ego_state: EgoStateSE3,
) -> jt.Float32[npt.NDArray[np.float32], "num_points 3"]:
    """
    One sweep's points moved into the anchor's rear-axle frame by the SE2 ego motion between its time and the anchor's.

    Args:
        scene_api: scene interface anchored at the current frame
        sweep: the sweep, its points in the ego frame at its own time
        anchor_ego_state: the ego state at the anchor time

    Returns:
        the points in the anchor ego frame; a sweep stamped with the anchor time stays as it is
    """
    if sweep.timestamp.time_us == anchor_ego_state.timestamp.time_us:
        return sweep.xyz
    pose_se2 = interpolate_ego_se2_at(
        scene_api,
        np.array([sweep.timestamp.time_us], dtype=np.int64),
        boundary_tolerance_us=_ANCHOR_SWEEP_TOLERANCE_US,
    )[0]
    sweep_in_anchor = abs_to_rel_se2(anchor_ego_state.rear_axle_se2, PoseSE2.from_array(pose_se2))
    moved = sweep.xyz.copy()
    moved[:, :2] = rel_to_abs_points_2d_array(sweep_in_anchor, moved[:, :2].astype(np.float64))
    return moved


def accumulate_lidar_in_anchor_frame(
    scene_api: SceneAPI,
    horizon_us: int,
    interval_us: int | None,
) -> jt.Float32[npt.NDArray[np.float32], "num_points 3"]:
    """
    The LiDAR stack concatenated into one cloud, every sweep moved into the ego frame at the scene's anchor time.

    The correction is the SE2 ego motion between a sweep's time and the anchor time; roll, pitch, height and
    in-sweep motion are not modelled. A sweep stamped with the anchor time stays as it is.

    Args:
        scene_api: scene interface anchored at the current frame
        horizon_us: how far back the oldest stacked sweep reaches
        interval_us: spacing of the stacked sweeps

    Returns:
        the anchor sweep followed by the past sweeps, in the anchor ego frame
    """
    sweeps = sample_lidar_stack(scene_api, horizon_us, interval_us)
    anchor_ego_state = anchor_ego_state_se3(scene_api)
    anchor_se2 = anchor_ego_state.rear_axle_se2
    moved = [sweep for sweep in sweeps if sweep.timestamp.time_us != anchor_ego_state.timestamp.time_us]
    if not moved:
        return np.concatenate([sweep.xyz for sweep in sweeps], axis=0)
    poses_se2 = interpolate_ego_se2_at(
        scene_api,
        np.array([sweep.timestamp.time_us for sweep in moved], dtype=np.int64),
        boundary_tolerance_us=max((interval_us or 0) // 2, _ANCHOR_SWEEP_TOLERANCE_US),
    )
    pose_by_sweep = {id(sweep): pose_se2 for sweep, pose_se2 in zip(moved, poses_se2, strict=True)}

    points: list[jt.Float32[npt.NDArray[np.float32], "num_points 3"]] = []
    for sweep in sweeps:
        pose_se2 = pose_by_sweep.get(id(sweep))
        if pose_se2 is None:
            points.append(sweep.xyz)
            continue
        sweep_in_anchor = abs_to_rel_se2(anchor_se2, PoseSE2.from_array(pose_se2))
        corrected = sweep.xyz.copy()
        corrected[:, :2] = rel_to_abs_points_2d_array(
            sweep_in_anchor,
            corrected[:, :2].astype(np.float64),
        )
        points.append(corrected)
    return np.concatenate(points, axis=0)


def camera_at_anchor(scene_api: SceneAPI, camera_id: CameraID) -> CameraFrame:
    """
    The recorded frame of one camera at the anchor iteration.

    Args:
        scene_api: scene interface anchored at the current frame
        camera_id: the camera to read

    Returns:
        the recorded frame

    Raises:
        ValueError: if that camera recorded no frame at the anchor iteration
    """
    camera = scene_api.get_camera_at_iteration(0, camera_id)
    if camera is None:
        raise ValueError(
            f"camera {camera_id.name} of scene {scene_api.scene_uuid} in log {scene_api.log_name} "
            "has no frame at its anchor iteration.",
        )
    return camera


def sample_past_camera(
    scene_api: SceneAPI,
    camera_id: CameraID,
    anchor_timestamp_us: int,
    horizon_us: int,
    interval_us: int | None,
) -> list[CameraFrame | None]:
    """
    The recorded frames of one camera over a past window, nearest first.

    Args:
        scene_api: scene interface anchored at the current frame
        camera_id: the camera to read
        anchor_timestamp_us: recorded timestamp the window is measured back from
        horizon_us: how far back the oldest frame reaches
        interval_us: spacing of the frames; a frame may sit half an interval off

    Returns:
        one entry per sampled offset, None where the stream had not started yet

    Raises:
        ValueError: if the window is not a whole number of intervals, or the stream
            dropped out inside its recorded coverage
    """

    def fetch(timestamp_us: int, criteria: Literal["nearest", "backward"]) -> CameraFrame | None:
        """
        Reads the camera's frame matching a timestamp.

        Args:
            timestamp_us: the target timestamp.
            criteria: how a recorded frame is matched to the timestamp.

        Returns:
            the matching frame, or None.
        """
        return scene_api.get_camera_at_timestamp(timestamp_us, camera_id, criteria=criteria)

    return _sample_past_stream(
        fetch=fetch,
        anchor_timestamp_us=anchor_timestamp_us,
        past_offsets_us=past_offsets_us(horizon_us, interval_us),
        tolerance_us=(interval_us or 0) // 2,
        stream_description=(f"camera {camera_id.name} of scene {scene_api.scene_uuid} in log {scene_api.log_name}"),
    )
