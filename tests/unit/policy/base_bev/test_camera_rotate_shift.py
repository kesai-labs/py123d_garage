# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The camera transform, the BEV labels and the planning labels of a moved BEV frame agree on where things are."""

from __future__ import annotations

import math

import torch

from py123d_garage.config.presets.policy.bevformer import bevformer
from py123d_garage.config.schema.policy.base_bev_config import ActionConfig
from py123d_garage.policy.base_bev.camera_rotate_shift import (
    NUM_BOX_COLUMNS,
    center_net_labels,
    comes_closer_to_agents,
    in_moved_frame,
    logged_bev_from_moved_bev,
    moved_bev_semantic,
    moved_boxes,
    recovery_labels,
    reverses,
)
from py123d_garage.policy.base_bev.planning_decoder.unicycle import fit_actions, rollout

_PERTURBATION = torch.tensor([0.75, math.radians(-4.0)])
_WIDE_MIN_X_M, _WIDE_MIN_Y_M = -4.0, -40.0


def test_camera_transform_and_label_transform_name_the_same_point() -> None:
    logged_points = torch.tensor([[10.0, 2.0], [40.0, -15.0], [0.0, 0.0]])
    moved_points, moved_headings = in_moved_frame(logged_points, torch.zeros(3), _PERTURBATION)
    homogeneous = torch.cat([moved_points, torch.zeros(3, 1), torch.ones(3, 1)], dim=-1)
    back = (logged_bev_from_moved_bev(_PERTURBATION) @ homogeneous.T).T
    assert torch.allclose(back[:, :2], logged_points, atol=1e-5)
    assert torch.allclose(moved_headings, torch.full((3,), math.radians(4.0)))
    # The moved ego sits 0.75 m left of the logged one, so the logged ego lies to its right.
    assert moved_points[2, 1] < 0.0


def test_semantic_raster_moves_like_the_points() -> None:
    config = bevformer()
    pixels_per_meter = config.lidar_config.bev_pixels_per_meter
    wide = torch.zeros(320, 288, dtype=torch.uint8)
    logged_point = torch.tensor([30.0, -6.0])
    column = int((logged_point[0] - _WIDE_MIN_X_M) * pixels_per_meter)
    row = int((logged_point[1] - _WIDE_MIN_Y_M) * pixels_per_meter)
    wide[row - 2 : row + 3, column - 2 : column + 3] = 7

    unmoved = moved_bev_semantic(wide, torch.zeros(2), config, _WIDE_MIN_X_M, _WIDE_MIN_Y_M)
    assert unmoved.shape == (config.lidar_config.bev_height_pixel, config.lidar_config.bev_width_pixel)
    assert torch.equal(unmoved, wide[32:288, 16:272])

    moved = moved_bev_semantic(wide, _PERTURBATION, config, _WIDE_MIN_X_M, _WIDE_MIN_Y_M)
    rows, columns = torch.nonzero(moved == 7, as_tuple=True)
    raster_point = torch.stack(
        [
            config.lidar_config.bev_min_x_m + (columns.float().mean() + 0.5) / pixels_per_meter,
            config.lidar_config.bev_min_y_m + (rows.float().mean() + 0.5) / pixels_per_meter,
        ],
    )
    moved_point, _ = in_moved_frame(logged_point[None], torch.zeros(1), _PERTURBATION)
    assert torch.allclose(raster_point, moved_point[0], atol=1.0 / pixels_per_meter)


def test_boxes_move_like_the_points_and_land_in_the_center_net_labels() -> None:
    config = bevformer()
    boxes = torch.zeros(1, NUM_BOX_COLUMNS)
    boxes[0, :5] = torch.tensor([30.0, -6.0, 0.3, 4.5, 2.0])
    boxes[0, 5] = 1.0  # vehicle
    boxes[0, 6] = 8.0
    moved = moved_boxes(boxes, _PERTURBATION)
    moved_point, _ = in_moved_frame(boxes[:, :2], boxes[:, 2], _PERTURBATION)
    assert torch.allclose(moved[0, :2], moved_point[0])
    assert torch.isclose(moved[0, 2], torch.tensor(0.3 + math.radians(4.0)))

    labels = center_net_labels(moved, config, torch.tensor(True))
    cells_per_meter = config.lidar_config.bev_pixels_per_meter / config.bev_semantic_config.bev_downsample_factor
    row, column = torch.nonzero(labels.center_net_heatmap[0] == 1.0)[0]
    assert int(column) == math.floor(float(moved[0, 0] - config.lidar_config.bev_min_x_m) * cells_per_meter)
    assert int(row) == math.floor(float(moved[0, 1] - config.lidar_config.bev_min_y_m) * cells_per_meter)
    assert float(labels.center_net_avg_factor) == 1.0
    assert labels.center_net_velocity is not None
    assert float(labels.center_net_velocity[0, row, column]) == 8.0
    assert torch.equal(logged_bev_from_moved_bev(torch.zeros(2)), torch.eye(4))


def _action_config() -> ActionConfig:
    config = bevformer().planning_config.unicycle_action_config
    assert config is not None
    return config


_ACTION_CONFIG = _action_config()
_PATH_ARCS_M = torch.arange(1, 33, dtype=torch.float32)


def _logged(speed_mps: float, radius_m: float | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A logged trajectory at constant speed, its fitted actions and its path, straight or turning left on a circle."""
    curvature = 0.0 if radius_m is None else 1.0 / radius_m
    actions = torch.zeros(64, 2)
    actions[:, 1] = curvature / _ACTION_CONFIG.curvature_std_per_m
    speed = torch.tensor(speed_mps)
    trajectory = rollout(actions[None], speed[None], _ACTION_CONFIG)[0]
    if speed_mps == 0.0:
        trajectory = torch.zeros(64, 3)
    if radius_m is None:
        path = torch.stack([_PATH_ARCS_M, torch.zeros(32), torch.zeros(32)], dim=-1)
    else:
        angles = _PATH_ARCS_M / radius_m
        path = torch.stack([radius_m * torch.sin(angles), radius_m * (1.0 - torch.cos(angles)), angles], dim=-1)
    return trajectory, fit_actions(trajectory, speed, _ACTION_CONFIG), path


def _in_logged_frame(poses: torch.Tensor, perturbation: torch.Tensor) -> torch.Tensor:
    transform = logged_bev_from_moved_bev(perturbation)
    return (transform[:2, :2] @ poses[:, :2].T).T + transform[:2, 3]


def test_recovery_starts_at_the_moved_ego_and_returns_onto_the_logged_line_without_overshoot() -> None:
    perturbation = torch.tensor([0.5, math.radians(2.5)])
    for radius_m in (None, 40.0):
        trajectory, action, path = _logged(10.0, radius_m)
        speed = torch.tensor(10.0)
        recovery, recovery_path = recovery_labels(
            trajectory,
            action,
            path,
            speed,
            perturbation,
            _ACTION_CONFIG,
        )
        assert recovery_path is not None
        back = _in_logged_frame(recovery, perturbation)
        gaps_m = torch.linalg.vector_norm(back - trajectory[:, :2], dim=-1)
        # Signed distance to the left of the logged line: the x axis, or the circle around (0, radius).
        if radius_m is None:
            lateral_m = back[:, 1]
        else:
            lateral_m = radius_m - torch.linalg.vector_norm(back - torch.tensor([0.0, radius_m]), dim=-1)
        # The first pose drives on from the moved ego along its own heading.
        assert float(torch.linalg.vector_norm(recovery[0, :2] - trajectory[0, :2])) < 0.05
        assert abs(float(recovery[0, 2] - trajectory[0, 2])) < 0.01
        # Back within 5 cm of the logged line after about 2 s and on it from 4 s on. The poses keep the logged step
        # lengths, so they lie as far ahead of the logged ones as the moved line was shorter inside the bend.
        assert float(lateral_m[25:].abs().max()) < 0.05
        assert float(lateral_m[40:].abs().max()) < 0.005
        assert float(gaps_m[40:].max()) < (0.05 if radius_m is None else 0.3)
        # Never crosses past the logged line: the offset shrinks without ringing.
        assert float(lateral_m.min()) > -0.01
        path_back = _in_logged_frame(recovery_path, perturbation)
        if radius_m is None:
            path_lateral_m = path_back[:, 1]
        else:
            path_lateral_m = radius_m - torch.linalg.vector_norm(path_back - torch.tensor([0.0, radius_m]), dim=-1)
        assert float(path_lateral_m[25:].abs().max()) < 0.005


def test_recovery_actions_fit_as_well_as_the_logged_ones() -> None:
    for speed_mps, radius_m in ((5.0, 15.0), (10.0, None), (20.0, 40.0)):
        trajectory, action, path = _logged(speed_mps, radius_m)
        speed = torch.tensor(speed_mps)
        recovery, _ = recovery_labels(
            trajectory,
            action,
            path,
            speed,
            _PERTURBATION,
            _ACTION_CONFIG,
        )
        recovery_action = fit_actions(recovery, speed, _ACTION_CONFIG)
        logged_error_m = torch.linalg.vector_norm(
            rollout(action[None], speed[None], _ACTION_CONFIG)[0, :, :2] - trajectory[:, :2],
            dim=-1,
        )
        recovery_error_m = torch.linalg.vector_norm(
            rollout(recovery_action[None], speed[None], _ACTION_CONFIG)[0, :, :2] - recovery[:, :2],
            dim=-1,
        )
        assert float(recovery_error_m.max()) < float(logged_error_m.max()) + 0.02


def test_recovery_keeps_the_logged_step_lengths_and_accelerations_on_a_bend() -> None:
    # Inside a 15 m bend the moved line is shorter; the label still drives the logged distance per step.
    trajectory, action, path = _logged(5.0, 15.0)
    speed = torch.tensor(5.0)
    recovery, recovery_path = recovery_labels(
        trajectory,
        action,
        path,
        speed,
        torch.tensor([0.5, math.radians(3.5)]),
        _ACTION_CONFIG,
    )
    assert recovery_path is not None
    origin = torch.zeros(1, 2)
    logged_steps_m = torch.linalg.vector_norm(torch.diff(trajectory[:, :2], dim=0, prepend=origin), dim=-1)
    recovery_steps_m = torch.linalg.vector_norm(torch.diff(recovery[:, :2], dim=0, prepend=origin), dim=-1)
    # 2 mm per step is 0.02 m/s.
    assert float((recovery_steps_m - logged_steps_m).abs().max()) < 2e-3
    recovery_action = fit_actions(recovery, speed, _ACTION_CONFIG)
    accelerations = (recovery_action[:, 0] - action[:, 0]) * _ACTION_CONFIG.accel_std_mps2
    assert float(accelerations.abs().max()) < 0.1
    path_steps_m = torch.linalg.vector_norm(torch.diff(recovery_path[:, :2], dim=0, prepend=origin), dim=-1)
    assert float((path_steps_m - 1.0).abs().max()) < 5e-3


def test_a_backing_ego_is_told_apart_from_a_standing_or_driving_one() -> None:
    forward, _, _ = _logged(5.0)
    backward = forward.clone()
    backward[:, 0] = -forward[:, 0]
    standing = torch.zeros(64, 3)
    standing[:, :2] += 0.003 * torch.randn(64, 2, generator=torch.Generator().manual_seed(0))
    assert reverses(backward)
    assert not reverses(forward)
    assert not reverses(standing)


def test_recovery_of_a_standing_ego_keeps_it_standing_and_moves_its_path_back() -> None:
    trajectory, action, path = _logged(0.0)
    recovery, recovery_path = recovery_labels(
        trajectory,
        action,
        path,
        torch.tensor(0.0),
        torch.tensor([0.5, 0.0]),
        _ACTION_CONFIG,
    )
    assert recovery_path is not None
    assert float(torch.linalg.vector_norm(recovery[:, :2], dim=-1).max()) < 1e-4
    # The path leaves along the ego's line, 0.5 m beside the logged one, and is back on it within about 10 m.
    path_lateral = _in_logged_frame(recovery_path, torch.tensor([0.5, 0.0]))[:, 1]
    assert float(path_lateral[0]) > 0.4
    assert float(path_lateral[11:].abs().max()) < 0.01


def _parked_car(gap_m: float) -> torch.Tensor:
    """A parked car 8 m ahead, its side this far left of the side of an ego that drives straight along x."""
    box = torch.zeros(1, NUM_BOX_COLUMNS)
    box[0, :5] = torch.tensor([8.0, 1.1 + gap_m + 1.0, 0.0, 4.5, 2.0])
    box[0, 5] = 1.0
    return box


def test_a_recovery_that_passes_a_parked_car_closer_than_the_log_and_than_drivers_do_is_refused() -> None:
    trajectory, action, _ = _logged(10.0)
    speed = torch.tensor(10.0)
    toward, away = torch.tensor([0.5, 0.0]), torch.tensor([-0.5, 0.0])

    def refused(gap_m: float, perturbation: torch.Tensor) -> bool:
        recovery, _ = recovery_labels(trajectory, action, None, speed, perturbation, _ACTION_CONFIG)
        return comes_closer_to_agents(recovery, trajectory, _parked_car(gap_m), perturbation)

    # The log passes with 0.8 m; the ego is level with the car within half a second, still half a metre toward it.
    assert refused(0.8, toward)
    assert not refused(0.8, away)
    # 40 m further on the recovery is back on the logged line before the car.
    far = _parked_car(0.8)
    far[0, 0] = 48.0
    recovery, _ = recovery_labels(trajectory, action, None, speed, toward, _ACTION_CONFIG)
    assert not comes_closer_to_agents(recovery, trajectory, far, toward)
    # With 3 m to spare the pass stays wide; a log that is itself tight may still be left away from the car.
    assert not refused(3.0, toward)
    assert not refused(0.3, away)
    assert refused(0.3, toward)
    # No boxes, nothing to come close to.
    recovery, _ = recovery_labels(trajectory, action, None, speed, toward, _ACTION_CONFIG)
    assert not comes_closer_to_agents(recovery, trajectory, torch.zeros(0, NUM_BOX_COLUMNS), toward)


def test_a_car_driving_alongside_counts_where_it_will_be() -> None:
    trajectory, action, _ = _logged(10.0)
    speed = torch.tensor(10.0)
    toward = torch.tensor([0.5, 0.0])
    recovery, _ = recovery_labels(trajectory, action, None, speed, toward, _ACTION_CONFIG)
    # A car in the next lane, level with the ego, 0.8 m beside it.
    alongside = _parked_car(0.8)
    alongside[0, 0] = 1.4
    # Standing there it is passed before the recovery is back; at the ego's speed it stays beside it all the way.
    assert comes_closer_to_agents(recovery, trajectory, alongside, toward)
    alongside[0, 6] = 10.0
    assert comes_closer_to_agents(recovery, trajectory, alongside, toward)
    # 30 m behind and standing, it is never near.
    alongside[0, 0], alongside[0, 6] = -30.0, 0.0
    assert not comes_closer_to_agents(recovery, trajectory, alongside, toward)
