# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""A label grid past the logged ego states raises MissingEgoStatesError, so a dataset can leave the scene out."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from py123d.api import SceneAPI
from py123d.datatypes import EgoStateSE3, Timestamp
from py123d.datatypes.vehicle_state.ego_state_metadata import EgoStateSE3Metadata
from py123d.geometry import PoseSE3

from py123d_garage.datatypes.trajectory import TrajectorySE2
from py123d_garage.py123d_help.scene_readers import ego_state
from py123d_garage.py123d_help.scene_readers.ego_state import MissingEgoStatesError, sample_ego_se2

_ANCHOR_US = 15_099_333
_OFFSETS_US = [100_000 * (index + 1) for index in range(64)]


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


def _recorded_until(last_us: int) -> Callable[[Any, int, int], TrajectorySE2]:
    """A reader whose 100 Hz ego states stop at last_us."""

    def read(scene_api: Any, start_us: int, end_us: int) -> TrajectorySE2:
        timestamps_us = np.arange(start_us, min(last_us, end_us) + 1, 10_000, dtype=np.int64)
        poses = np.zeros((len(timestamps_us), 3))
        poses[:, 0] = (timestamps_us - start_us) / 1e5
        return TrajectorySE2(pose_se2_array=poses, timestamps_us=timestamps_us)

    return read


def test_a_hole_at_the_end_of_the_grid_raises_missing_ego_states(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ego_state, "logged_rear_axle_se2", _recorded_until(21_419_364))
    with pytest.raises(MissingEgoStatesError):
        sample_ego_se2(_scene_api(), _OFFSETS_US)


def test_a_covered_grid_samples_every_pose(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ego_state, "logged_rear_axle_se2", _recorded_until(_ANCHOR_US + 7_000_000))
    trajectory = sample_ego_se2(_scene_api(), _OFFSETS_US)
    np.testing.assert_allclose(trajectory.pose_se2_array[:, 0], np.array(_OFFSETS_US) / 1e5)


def test_a_grid_ending_inside_a_hole_is_interpolated_to_the_state_closing_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The egomotion past a Physical AI AV clip has holes; the labels cross them on straight lines."""
    hole_start_us, hole_end_us = _ANCHOR_US + 3_000_000, _ANCHOR_US + 20_000_000

    def read(scene_api: Any, start_us: int, end_us: int) -> TrajectorySE2:
        del scene_api
        timestamps_us = np.arange(_ANCHOR_US, hole_end_us + 1_000_000, 10_000, dtype=np.int64)
        timestamps_us = timestamps_us[(timestamps_us <= hole_start_us) | (timestamps_us >= hole_end_us)]
        timestamps_us = timestamps_us[(timestamps_us >= start_us) & (timestamps_us <= end_us)]
        poses = np.zeros((len(timestamps_us), 3))
        poses[:, 0] = (timestamps_us - _ANCHOR_US) / 1e5
        return TrajectorySE2(pose_se2_array=poses, timestamps_us=timestamps_us)

    monkeypatch.setattr(ego_state, "logged_rear_axle_se2", read)
    trajectory = sample_ego_se2(_scene_api(), _OFFSETS_US)
    np.testing.assert_allclose(trajectory.pose_se2_array[:, 0], np.array(_OFFSETS_US) / 1e5)
