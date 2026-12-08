# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""A camera frame is posed at its own time, not at whichever ego pose arrived last."""

from __future__ import annotations

import math

import numpy as np

from py123d_garage.evaluation.alpasim.help.ego_track import EgoTrack


def test_a_pose_between_two_observations_is_interpolated() -> None:
    track = EgoTrack()
    track.add(1_000_000, np.array([0.0, 0.0, 0.0, 0.0]))
    track.add(1_100_000, np.array([1.5, 0.2, 0.0, 0.1]))
    np.testing.assert_allclose(track.pose_at(1_050_000), [0.75, 0.1, 0.0, 0.05])


def test_a_frame_older_than_the_newest_pose_keeps_its_own_pose() -> None:
    track = EgoTrack()
    for step in range(6):
        track.add(1_000_000 + 100_000 * step, np.array([1.5 * step, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(track.pose_at(1_200_000)[0], 3.0)
    assert track.newest_timestamp_us == 1_500_000


def test_poses_out_of_order_and_repeated_times_keep_one_sorted_track() -> None:
    track = EgoTrack()
    track.add(1_200_000, np.array([2.0, 0.0, 0.0, 0.0]))
    track.add(1_000_000, np.array([0.0, 0.0, 0.0, 0.0]))
    track.add(1_200_000, np.array([4.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(track.pose_at(1_100_000)[0], 2.0)


def test_the_yaw_interpolates_across_the_wrap() -> None:
    track = EgoTrack()
    track.add(0, np.array([0.0, 0.0, 0.0, math.pi - 0.1]))
    track.add(100_000, np.array([0.0, 0.0, 0.0, -math.pi + 0.1]))
    assert abs(abs(track.pose_at(50_000)[3]) - math.pi) < 1e-9


def test_times_outside_the_track_hold_its_ends_and_old_poses_are_dropped() -> None:
    track = EgoTrack(retention_us=1_000_000)
    track.add(0, np.array([0.0, 0.0, 0.0, 0.0]))
    track.add(2_000_000, np.array([10.0, 0.0, 0.0, 0.0]))
    track.add(2_500_000, np.array([12.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(track.pose_at(0)[0], 10.0)
    np.testing.assert_allclose(track.pose_at(3_000_000)[0], 12.0)
