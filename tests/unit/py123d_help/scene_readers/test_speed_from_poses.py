# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The pose-fitted speed is exact under constant acceleration and reads the past window from the ego states."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from py123d.api import SceneAPI
from py123d.datatypes import EgoStateSE3, LogMetadata, Timestamp
from py123d.datatypes.vehicle_state.dynamic_state import DynamicStateSE3
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry.pose import PoseSE3
from py123d.geometry.vector import Vector3D

from py123d_garage.datatypes.trajectory import TrajectorySE2
from py123d_garage.py123d_help.scene_api.online_scene_api import OnlineSceneAPI
from py123d_garage.py123d_help.scene_readers import ego_state
from py123d_garage.py123d_help.scene_readers.ego_state import fit_speed_at_anchor, read_speed_from_poses

_ANCHOR_US = 7_000_000


def _straight(times_s: npt.NDArray[np.float64], speed: float, acceleration: float) -> npt.NDArray[np.float64]:
    x = speed * times_s + acceleration * times_s**2 / 2
    return np.stack([x, np.zeros_like(x)], axis=1)


def test_quadratic_fit_is_exact_under_constant_acceleration() -> None:
    times_s = np.linspace(-0.5, 0.0, 6, dtype=np.float64)
    assert fit_speed_at_anchor(times_s, _straight(times_s, 10.0, 2.5)) == pytest.approx(10.0, abs=1e-9)
    assert fit_speed_at_anchor(times_s, _straight(times_s, 0.0, -1.0)) == pytest.approx(0.0, abs=1e-9)


def test_quadratic_fit_follows_a_curve_within_a_percent() -> None:
    times_s = np.linspace(-0.5, 0.0, 6, dtype=np.float64)
    radius_m, speed = 30.0, 10.0
    angle = speed / radius_m * times_s
    xy = np.stack([radius_m * np.sin(angle), radius_m * (1.0 - np.cos(angle))], axis=1)
    assert fit_speed_at_anchor(times_s, xy) == pytest.approx(speed, rel=0.01)


def test_quadratic_fit_is_unbiased_under_pose_noise() -> None:
    times_s = np.linspace(-0.5, 0.0, 6, dtype=np.float64)
    generator = np.random.default_rng(0)
    estimates = [
        fit_speed_at_anchor(times_s, _straight(times_s, 10.0, 1.0) + generator.normal(0.0, 0.01, (6, 2)))
        for _ in range(400)
    ]
    assert np.mean(estimates) == pytest.approx(10.0, abs=0.03)
    assert np.std(estimates) < 0.3


class _Scene:
    def get_modality_metadata(self, modality_type: object, modality_id: object = None) -> None:
        """No front camera frame: the scene is anchored at its sync row."""
        return

    def get_ego_state_se3_at_iteration(self, index: int) -> EgoStateSE3:
        del index
        metadata = EgoStateSE3Metadata(
            vehicle_name="test",
            width=1.8,
            length=4.5,
            height=1.5,
            wheel_base=2.7,
            center_to_imu_se3=PoseSE3.identity(),
            rear_axle_to_imu_se3=PoseSE3.identity(),
        )
        return EgoStateSE3.from_imu(PoseSE3.identity(), metadata, Timestamp.from_us(_ANCHOR_US))


SceneAPI.register(_Scene)


def _scene_api() -> Any:
    return _Scene()


def _recorded(timestamps_us: npt.NDArray[np.int64], speed: float, acceleration: float) -> TrajectorySE2:
    times_s = (timestamps_us - _ANCHOR_US) / 1e6
    poses = np.concatenate([_straight(times_s, speed, acceleration), np.zeros((len(times_s), 1))], axis=1)
    return TrajectorySE2(pose_se2_array=poses, timestamps_us=timestamps_us.astype(np.int64))


def test_reader_fits_the_recorded_poses_of_the_past_window(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[tuple[int, int]] = []

    def fake_read(scene_api: Any, start_timestamp_us: int, end_timestamp_us: int) -> TrajectorySE2:
        requested.append((start_timestamp_us, end_timestamp_us))
        return _recorded(np.arange(start_timestamp_us + 30_000, end_timestamp_us + 1, 50_000, dtype=np.int64), 8.0, 1.5)

    monkeypatch.setattr(ego_state, "logged_rear_axle_se2", fake_read)
    speed = read_speed_from_poses(_scene_api(), window_us=500_000)
    assert speed == pytest.approx(8.0, abs=1e-6)
    assert requested == [(_ANCHOR_US - 500_000, _ANCHOR_US)]


def test_reader_gives_up_with_fewer_than_three_recorded_poses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ego_state,
        "logged_rear_axle_se2",
        lambda scene_api, start, end: _recorded(np.array([end - 100_000, end], dtype=np.int64), 8.0, 0.0),
    )
    assert read_speed_from_poses(_scene_api(), window_us=500_000) is None


def test_reader_runs_on_the_online_scene_of_closed_loop_evaluation() -> None:
    """The closed-loop driver serves an OnlineSceneAPI, which has no log directory; the reader goes through SceneAPI."""
    ego_metadata = EgoStateSE3Metadata(
        vehicle_name="test_vehicle",
        width=2.0,
        length=4.5,
        height=1.6,
        wheel_base=2.8,
        center_to_imu_se3=PoseSE3.identity(),
        rear_axle_to_imu_se3=PoseSE3.from_list([-1.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
    )
    scene = OnlineSceneAPI(
        log_metadata=LogMetadata(dataset="test", split="", log_name="", location=None),
        modality_metadatas={ego_metadata.modality_key: ego_metadata},
        iteration_interval_us=100_000,
        num_history_iterations=4,
    )
    timestamps_us = np.arange(_ANCHOR_US - 1_000_000, _ANCHOR_US + 1, 50_000, dtype=np.int64)
    for timestamp_us, (x, _) in zip(
        timestamps_us,
        _straight((timestamps_us - _ANCHOR_US) / 1e6, 8.0, 1.5),
        strict=True,
    ):
        ego_state_se3 = EgoStateSE3.from_imu(
            imu_se3=PoseSE3.from_list([float(x), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            metadata=ego_metadata,
            timestamp=Timestamp.from_us(int(timestamp_us)),
            dynamic_state_se3=DynamicStateSE3(
                velocity=Vector3D(0.0, 0.0, 0.0),
                acceleration=Vector3D(0.0, 0.0, 0.0),
                angular_velocity=Vector3D(0.0, 0.0, 0.0),
            ),
        )
        scene.append(int(timestamp_us), {ego_metadata.modality_key: ego_state_se3})
    assert read_speed_from_poses(scene.snapshot(), window_us=500_000) == pytest.approx(8.0, abs=1e-6)
