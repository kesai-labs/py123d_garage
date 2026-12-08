# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""
The LiDAR depth label's kernels: the moving-agent regions, the projection against project_pillars, and the depth
loss that leaves out unlabelled pixels.
"""

from __future__ import annotations

import numpy as np
import torch

from py123d_garage.config.schema.policy.base_bev_config import CameraConfig
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.features import project_pillars
from py123d_garage.policy.base_bev.lidar_depth import (  # pyright: ignore[reportPrivateUsage]
    _accumulate_sweep,
    _box_frames,
    _in_any_box,
    _lens,
)
from tests.unit.policy.base_bev.camera_geometry import camera_geometry

# A car 4 m long at x 20 m heading along x; the anchor sweep and one 0.5 s earlier, when it was 5 m behind at 10 m/s.
_CAR = np.array([[20.0, 0.0, 0.0, 4.0, 2.0]])
_BACK_M = np.array([[0.0], [5.0]])


def test_a_moving_car_region_reaches_back_to_where_it_was_at_each_sweep() -> None:
    # The car's anchor-sweep point, its point 0.5 s back, the same place in the anchor sweep, and a pole.
    points = np.array([[20.0, 0.0], [15.0, 0.0], [15.0, 0.0], [30.0, 5.0]])
    sweep_ids = [0, 1, 0, 1]
    inside = [
        bool(_in_any_box(x, y, _box_frames(_CAR, 0.5, _BACK_M[sweep]), _BACK_M[sweep]))
        for (x, y), sweep in zip(points, sweep_ids, strict=True)
    ]
    assert inside == [True, True, False, False]


def test_a_moving_point_counts_only_near_the_camera_time_and_lands_where_project_pillars_puts_it() -> None:
    config = BevformerConfig(camera_config=CameraConfig(image_width=128, image_height=64))
    camera_from_bev, camera_model = camera_geometry(config)
    generator = torch.Generator().manual_seed(0)
    points = torch.rand(200, 3, generator=generator) * torch.tensor([40.0, 20.0, 3.0]) + torch.tensor([2.0, -10.0, 0.0])
    pose = camera_from_bev[0, 0, 0].double().numpy()
    lens = _lens(camera_model[0, 0, 0])
    tile_height, tile_width = 16, 32
    no_boxes = np.zeros((0, 5))
    # One box that holds every point marks them all as a moving agent's.
    everywhere = np.array([[22.0, 0.0, 0.0, 100.0, 100.0]])

    def nearest(moving_boxes: np.ndarray, frame_us: int) -> np.ndarray:
        reach = np.zeros(len(moving_boxes))
        depth = np.full((1, tile_height * tile_width), np.inf, dtype=np.float32)
        _accumulate_sweep(
            points.float().numpy(),
            _box_frames(no_boxes, 0.0, np.zeros(0)),
            False,
            1.0,
            0.0,
            0.0,
            0.0,
            np.float32(0.0),
            _box_frames(moving_boxes, 0.0, reach),
            reach,
            0,
            np.array([frame_us], dtype=np.int64),
            50_000,
            np.ascontiguousarray(pose[None, :3, :3]),
            np.ascontiguousarray(pose[None, :3, 3]),
            lens[None],
            tile_height,
            tile_width,
            depth,
        )
        return depth[0]

    static = nearest(no_boxes, 0)
    locations, visible = project_pillars(points, camera_from_bev[:1, :1, :1], camera_model[:1, :1, :1])
    columns = (locations[0, 0, 0, :, 0] * tile_width).long().clamp(0, tile_width - 1)
    rows = (locations[0, 0, 0, :, 1] * tile_height).long().clamp(0, tile_height - 1)
    hit = np.zeros(tile_height * tile_width, dtype=np.bool_)
    hit[(rows * tile_width + columns)[visible[0, 0, 0]].numpy()] = True
    assert hit.any()
    assert np.array_equal(np.isfinite(static), hit)
    assert np.array_equal(np.isfinite(nearest(everywhere, 0)), hit)
    assert not np.isfinite(nearest(everywhere, 100_000)).any()


def test_a_moved_sweep_drops_the_ego_body_at_its_own_time_and_lands_in_the_anchor_frame() -> None:
    config = BevformerConfig(camera_config=CameraConfig(image_width=128, image_height=64))
    camera_from_bev, camera_model = camera_geometry(config)
    pose = camera_from_bev[0, 0, 0].double().numpy()
    tile_height, tile_width = 16, 32
    # A return on the ego's own body and a wall 20 m ahead, both in the frame of a sweep taken 10 m behind the anchor.
    points = np.array([[1.0, 0.0, 1.0], [20.0, 0.0, 1.0]], dtype=np.float32)
    ego = _box_frames(np.array([[1.5, 0.0, 0.0, 5.0, 2.0]]), 0.3, np.zeros(1))

    def nearest(moves: bool, shift_x: float) -> np.ndarray:
        depth = np.full((1, tile_height * tile_width), np.inf, dtype=np.float32)
        _accumulate_sweep(
            points,
            ego,
            moves,
            1.0,
            0.0,
            shift_x,
            0.0,
            np.float32(0.0),
            _box_frames(np.zeros((0, 5)), 0.0, np.zeros(0)),
            np.zeros(0),
            0,
            np.zeros(1, dtype=np.int64),
            50_000,
            np.ascontiguousarray(pose[None, :3, :3]),
            np.ascontiguousarray(pose[None, :3, 3]),
            _lens(camera_model[0, 0, 0])[None],
            tile_height,
            tile_width,
            depth,
        )
        return depth[0]

    at_anchor, behind = nearest(False, 0.0), nearest(True, -10.0)
    # Only the wall lands, never the ego's body, and from 10 m behind it is 10 m nearer in the anchor's frame.
    assert np.isfinite(at_anchor).sum() == 1
    assert np.isfinite(behind).sum() == 1
    assert float(at_anchor[np.isfinite(at_anchor)][0] - behind[np.isfinite(behind)][0]) == 10.0
