# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Simulator frame (x as CARLA, y = -CARLA y, heading = -CARLA yaw) and polyline helpers."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

SIMPLIFY_TOLERANCE_M = 0.1

MAX_POINT_SPACING_M = 10.0


def to_sim_xy(x, y):
    return x, -y


def to_sim_heading(yaw_deg):
    return -math.radians(yaw_deg)


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def simplify(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Ramer-Douglas-Peucker on xy, then segments longer than MAX_POINT_SPACING_M split evenly. Returns indices."""
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = points[i, :2], points[j, :2]
        ab = b - a
        length = np.hypot(*ab)
        rel = points[i + 1 : j, :2] - a
        if length < 1e-9:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        else:
            dist = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / length
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    indices = np.flatnonzero(keep)
    out = [indices[0]]
    for i, j in itertools.pairwise(indices):
        length = np.hypot(*(points[j, :2] - points[i, :2]))
        pieces = math.ceil(length / MAX_POINT_SPACING_M - 1e-9)
        out.extend(round(i + (j - i) * p / pieces) for p in range(1, pieces))
        out.append(j)
    return np.array(out)


def polyline_headings(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    heading = np.arctan2(np.diff(y), np.diff(x))
    return np.append(heading, heading[-1]).astype(np.float32)


@dataclass(eq=False)
class Polyline:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    heading: np.ndarray
    width: np.ndarray | None = None
    speed_limit: float = 0.0
    length: float = 0.0
    successors: list[int] = field(default_factory=list)


def resample(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Points every `step` metres along a polyline (N, 2)."""
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    query = np.arange(0.0, arc[-1] + step, step).clip(max=arc[-1])
    return np.stack([np.interp(query, arc, points[:, k]) for k in range(2)], 1)


def ego_frame(x, y, ex, ey, c, s):
    dx, dy = x - ex, y - ey
    return dx * c + dy * s, -dx * s + dy * c


def segment_distance(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    t = np.clip(
        ((px - ax) * dx + (py - ay) * dy) / np.maximum(dx * dx + dy * dy, 1e-12),
        0.0,
        1.0,
    )
    return np.hypot(ax + t * dx - px, ay + t * dy - py)
