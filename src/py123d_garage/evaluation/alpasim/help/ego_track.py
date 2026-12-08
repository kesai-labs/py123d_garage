# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The ego poses a rollout has observed, read back at any time between them."""

from __future__ import annotations

import jaxtyping as jt
import numpy as np
import numpy.typing as npt

from py123d_garage.datatypes.numerics import PositiveInt

# Longer than the oldest camera row a policy reads, so a late frame still finds its pose.
_RETENTION_US = 10_000_000


class EgoTrack:
    """The observed (x, y, z, yaw) ego poses of one rollout, in the local frame, by time."""

    def __init__(self, retention_us: PositiveInt = _RETENTION_US) -> None:
        """
        Starts an empty track.

        Args:
            retention_us: how far behind the newest pose older poses are kept.
        """
        self._retention_us = retention_us
        self._timestamps_us: list[int] = []
        self._poses: list[jt.Float64[npt.NDArray[np.float64], " 4"]] = []

    def add(self, timestamp_us: int, pose: jt.Float64[npt.NDArray[np.float64], " 4"]) -> None:
        """
        Records one observed pose; a pose at a time already recorded replaces it.

        Args:
            timestamp_us: the pose's time.
            pose: the (x, y, z, yaw) of the ego.
        """
        index = int(np.searchsorted(self._timestamps_us, timestamp_us))
        if index < len(self._timestamps_us) and self._timestamps_us[index] == timestamp_us:
            self._poses[index] = pose
        else:
            self._timestamps_us.insert(index, timestamp_us)
            self._poses.insert(index, pose)
        while self._timestamps_us[0] < self._timestamps_us[-1] - self._retention_us:
            self._timestamps_us.pop(0)
            self._poses.pop(0)

    @property
    def newest_timestamp_us(self) -> int | None:
        """The newest pose's time, or None while the track is empty."""
        return self._timestamps_us[-1] if self._timestamps_us else None

    def pose_at(self, timestamp_us: int) -> jt.Float64[npt.NDArray[np.float64], " 4"]:
        """
        The pose at a time, interpolated between the observed poses around it and held at the ends.

        Args:
            timestamp_us: the time.

        Returns:
            the (x, y, z, yaw) of the ego.
        """
        assert self._timestamps_us, "an empty track has no pose"
        poses = np.array(self._poses, dtype=np.float64)
        poses[:, 3] = np.unwrap(poses[:, 3])
        pose = np.array(
            [np.interp(timestamp_us, self._timestamps_us, poses[:, index]) for index in range(4)],
            dtype=np.float64,
        )
        pose[3] = (pose[3] + np.pi) % (2.0 * np.pi) - np.pi
        return pose
