# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The scene's anchor: the ego state at the time its front camera image shows."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from py123d.api import SceneAPI
from py123d.datatypes import CameraID, EgoStateSE3, Timestamp
from py123d.datatypes.sensors.pinhole_camera import PinholeCameraMetadata
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry import PoseSE3
from typing_extensions import override

from py123d_garage.py123d_help.scene_readers import anchor_ego_state_se3, anchor_timestamp_us

_ROW_US = 1_000_000
_EGO_PERIOD_US = 100_000
_SPEED_MPS = 10.0


def _ego_metadata() -> EgoStateSE3Metadata:
    return EgoStateSE3Metadata(
        vehicle_name="test",
        width=1.8,
        length=4.5,
        height=1.5,
        wheel_base=2.7,
        center_to_imu_se3=PoseSE3.identity(),
        rear_axle_to_imu_se3=PoseSE3.identity(),
    )


def _imu_pose(timestamp_us: int) -> PoseSE3:
    """Straight travel along x at a constant speed."""
    return PoseSE3(x=_SPEED_MPS * timestamp_us / 1e6, y=0.0, z=0.0, qw=1.0, qx=0.0, qy=0.0, qz=0.0)


class _Scene:
    """SceneAPI stand-in: 10 Hz ego states around the sync row and one front camera frame."""

    def __init__(self, camera_us: int | None, time_offset_us: int = 0, last_ego_us: int = _ROW_US + 500_000) -> None:
        self._camera_us = camera_us
        self._time_offset_us = time_offset_us
        self._ego_us = np.arange(_ROW_US - 500_000, last_ego_us + 1, _EGO_PERIOD_US, dtype=np.int64)

    def get_modality_metadata(self, modality_type: object, modality_id: object = None) -> PinholeCameraMetadata | None:
        del modality_type
        if self._camera_us is None or modality_id != CameraID.PCAM_F0:
            return None
        return PinholeCameraMetadata(
            camera_name="front",
            camera_id=CameraID.PCAM_F0,
            intrinsics=None,
            distortion=None,
            width=64,
            height=48,
            camera_to_imu_se3=PoseSE3.identity(),
            time_offset_us=self._time_offset_us,
        )

    def get_camera_at_iteration(self, iteration: int, camera_id: CameraID) -> Any:
        del iteration, camera_id
        assert self._camera_us is not None
        return type("Frame", (), {"timestamp": Timestamp.from_us(self._camera_us)})()

    def get_ego_state_se3_at_iteration(self, iteration: int) -> EgoStateSE3:
        del iteration
        return EgoStateSE3.from_imu(_imu_pose(_ROW_US), _ego_metadata(), Timestamp.from_us(_ROW_US))

    def get_ego_imu_se3_between_timestamps(
        self,
        start_us: int,
        end_us: int,
        inclusive: str = "left",
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
        del inclusive
        timestamps_us = self._ego_us[(self._ego_us >= start_us) & (self._ego_us <= end_us)]
        poses = np.array([_imu_pose(int(timestamp_us)).array for timestamp_us in timestamps_us]).reshape(-1, 7)
        return timestamps_us, poses


SceneAPI.register(_Scene)


def test_without_a_front_camera_the_anchor_is_the_sync_row() -> None:
    scene = _Scene(camera_us=None)
    assert anchor_timestamp_us(scene) is None  # pyright: ignore[reportArgumentType]
    assert anchor_ego_state_se3(scene).timestamp.time_us == _ROW_US  # pyright: ignore[reportArgumentType]


def test_an_image_at_the_sync_row_time_keeps_the_logged_state() -> None:
    """Simulators stamp image and pose with one time: the anchor is the logged state itself."""
    scene = _Scene(camera_us=_ROW_US)
    state = anchor_ego_state_se3(scene)  # pyright: ignore[reportArgumentType]
    assert state.timestamp.time_us == _ROW_US
    assert state.imu_se3.x == _imu_pose(_ROW_US).x


@pytest.mark.parametrize(("camera_us", "time_offset_us"), [(_ROW_US + 55_000, 0), (_ROW_US - 13_000, 16_666)])
def test_the_anchor_is_interpolated_at_the_image_time(camera_us: int, time_offset_us: int) -> None:
    scene = _Scene(camera_us=camera_us, time_offset_us=time_offset_us)
    state = anchor_ego_state_se3(scene)  # pyright: ignore[reportArgumentType]
    assert state.timestamp.time_us == camera_us + time_offset_us
    assert state.imu_se3.x == pytest.approx(_SPEED_MPS * (camera_us + time_offset_us) / 1e6, abs=1e-9)


def test_an_image_past_the_logged_states_takes_the_nearest_pose() -> None:
    """Closed loop: the newest image may be newer than the newest ego state."""
    scene = _Scene(camera_us=_ROW_US + 30_000, last_ego_us=_ROW_US)
    state = anchor_ego_state_se3(scene)  # pyright: ignore[reportArgumentType]
    assert state.timestamp.time_us == _ROW_US + 30_000
    assert state.imu_se3.x == _imu_pose(_ROW_US).x


class _LogScene(_Scene):
    """A log-backed scene: it serves single columns, and reading its camera would decode the frame."""

    def get_modality_column_at_iteration(self, iteration: int, column: str, *_: Any) -> int | None:
        assert (iteration, column) == (0, "timestamp_us")
        return self._camera_us

    @override
    def get_camera_at_iteration(self, iteration: int, camera_id: CameraID) -> Any:
        raise AssertionError("the anchor time must come from the timestamp column, not from a decoded frame")


class _Handle:
    """Stands in for the training dataset's scene handle, which forwards every attribute to the scene."""

    def __init__(self, scene: _Scene) -> None:
        self._scene = scene

    def __getattr__(self, name: str) -> Any:
        return getattr(self._scene, name)


SceneAPI.register(_Handle)


def test_a_log_scene_behind_a_handle_reads_the_timestamp_column_alone() -> None:
    scene = _Handle(_LogScene(camera_us=_ROW_US + 55_000))
    assert anchor_timestamp_us(scene) == _ROW_US + 55_000  # pyright: ignore[reportArgumentType]
    assert anchor_ego_state_se3(scene).timestamp.time_us == _ROW_US + 55_000  # pyright: ignore[reportArgumentType]
