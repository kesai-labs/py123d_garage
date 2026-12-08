# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""
Camera rotate-shift: a speed-gated lateral shift and yaw of the BEV frame against the logged ego, which every BEV policy
can draw for its training samples, and the labels seen from the moved frame. The policies read it from a wide store:
the BEV semantic raster past the BEV grid and every box of the scene.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import cast

import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
from py123d.datatypes import DefaultBoxDetectionLabel
from py123d.geometry import BoundingBoxSE2Index

from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.config.schema.policy.base_bev_config import ActionConfig, BevPolicyConfig, DetrFrames
from py123d_garage.datatypes.tensor import PER_SAMPLE
from py123d_garage.policy.base_bev.features import BevCameraGeometryFeatures
from py123d_garage.policy.base_bev.labels import BevLabels, padded_detr_slots, seen_detr_boxes
from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import (
    CenterNetLabels,
    gaussian_radius,
    gen_gaussian_target,
)
from py123d_garage.policy.base_bev.perception_decoder.detr_decoder import DetrBoxLabels
from py123d_garage.policy.base_bev.planning_decoder.unicycle import STEP_S

# Columns of the stored boxes after the (x, y, yaw, length, width) of BoundingBoxSE2Index.
BOX_LABEL_COLUMN: int = len(BoundingBoxSE2Index)
BOX_SPEED_COLUMN: int = len(BoundingBoxSE2Index) + 1
# LiDAR points of the anchor sweep inside the 3D box; -1 for a log without LiDAR and for a past camera row's box.
BOX_LIDAR_POINTS_COLUMN: int = len(BoundingBoxSE2Index) + 2
# The agent's track within the sample, the same number in every camera row; -1 for a box without a track token.
BOX_TRACK_COLUMN: int = len(BoundingBoxSE2Index) + 3
NUM_BOX_COLUMNS: int = len(BoundingBoxSE2Index) + 4

# IoU a box shifted by the heatmap Gaussian's radius still keeps with its label box.
_CENTER_NET_GAUSSIAN_MIN_OVERLAP: float = 0.3

# A pose less than this past the furthest one before it is a standing ego's jitter, not a distance driven.
_MIN_STEP_M: float = 1e-3

# The recovery: the lateral offset to the logged line returns along a minimum-jerk profile, the classic model of a
# human movement (Flash and Hogan, 1985), so it is smooth and does not ring. Its duration is the shortest within the
# bounds of a firm human correction. The bounds are what drivers do: over 1609 moving logged samples of nuPlan, NuRec
# and PAI-AV, the largest lateral jerk per 6.4 s is 2.2 m/s^3 at the 95th percentile and 3.9 at the 99th, the largest
# lateral acceleration 2.4 and 3.6 m/s^2. A 0.5 m offset takes 2 s (jerk-bound, 0.7 m/s^2 at most).
RECOVERY_MAX_LATERAL_ACCEL_MPS2: float = 3.0
RECOVERY_MAX_LATERAL_JERK_MPS3: float = 4.0
# Below this speed the recovery is the one driven at it: a standing or starting ego steers back over ~10 m.
_RECOVERY_MIN_SPEED_MPS: float = 5.0
# Shortest and longest return, and the search over durations: each candidate 5 % longer than the one before. AlpaSim's
# MPC tracks the plan over 2 s and ignores the first second of it, so a faster return would not be driven anyway.
_RECOVERY_MIN_DURATION_S: float = 1.0
_RECOVERY_MAX_DURATION_S: float = 10.0
_RECOVERY_DURATION_GROWTH: float = 1.05
# A return may cross past the logged line by this much more than the least crossing within the bounds.
_RECOVERY_CROSSING_TOLERANCE_M: float = 0.01
# The offset profile is tabulated every 0.1 m of driven distance.
_RECOVERY_TABLE_STEP_M: float = 0.1
# A logged ego that backs up further than this is not perturbed.
_MAX_REVERSE_M: float = 0.3
# A recovery may not come closer to another agent than this, unless the logged drive is as close: drivers keep at least
# this gap in 95 % of the logged samples (5th percentile of the closest gap over 3 s: 0.5 to 0.8 m per dataset).
_MIN_CLEARANCE_M: float = 0.5
# A recovery counts as closer than the logged drive from this much on.
_CLEARANCE_TOLERANCE_M: float = 0.05
# The agents move on at their speed along their heading for this long; a later box is a guess.
_CLEARANCE_HORIZON_STEPS: int = 40
# The ego's footprint around its rear axle, a large passenger car with its mirrors.
_EGO_HALF_LENGTH_M: float = 2.6
_EGO_HALF_WIDTH_M: float = 1.1
_EGO_CENTER_AHEAD_M: float = 1.4

_generators: dict[int, torch.Generator] = {}


def logged_bev_from_moved_bev(perturbation: jt.Float[torch.Tensor, 2]) -> jt.Float[torch.Tensor, "4 4"]:
    """
    The rigid transform taking coordinates of the moved BEV frame to the logged one.

    Args:
        perturbation: (lateral shift in m, yaw in rad) of the moved frame.

    Returns:
        the homogeneous transform; heights are unchanged.
    """
    lateral_shift_m, yaw_rad = float(perturbation[0]), float(perturbation[1])
    transform = torch.eye(4)
    transform[0, 0] = transform[1, 1] = math.cos(yaw_rad)
    transform[0, 1] = -math.sin(yaw_rad)
    transform[1, 0] = math.sin(yaw_rad)
    transform[1, 3] = lateral_shift_m
    return transform


def in_moved_frame(
    points: jt.Float[torch.Tensor, "*batch num_points 2"],
    headings: jt.Float[torch.Tensor, "*batch num_points"],
    perturbation: jt.Float[torch.Tensor, "*batch 2"],
) -> tuple[jt.Float[torch.Tensor, "*batch num_points 2"], jt.Float[torch.Tensor, "*batch num_points"]]:
    """
    Re-expresses points and headings of the logged BEV frame in the moved one.

    Args:
        points: (x, y) in the logged frame.
        headings: yaw in the logged frame.
        perturbation: (lateral shift in m, yaw in rad) of the moved frame.

    Returns:
        the points and headings in the moved frame.
    """
    lateral_shift_m = perturbation[..., 0, None]
    yaw_rad = perturbation[..., 1, None]
    cos, sin = torch.cos(yaw_rad), torch.sin(yaw_rad)
    x = points[..., 0]
    y = points[..., 1] - lateral_shift_m
    return torch.stack([cos * x + sin * y, cos * y - sin * x], dim=-1), headings - yaw_rad


def _as_numpy(tensor: torch.Tensor) -> npt.NDArray[np.float64]:
    """The tensor as a float64 numpy array."""
    return cast("npt.NDArray[np.float64]", tensor.detach().double().numpy())  # pyright: ignore[reportUnknownMemberType]


def _minimum_jerk(
    start_offset: float,
    start_rate: float,
    max_acceleration: float,
    max_jerk: float,
) -> tuple[float, npt.NDArray[np.float64]]:
    """
    The quintic from an offset and its rate at zero acceleration to rest at zero: the shortest within the bounds that
    crosses to the other side no further than the least crossing any duration within them allows, plus 1 cm.

    A rate toward zero carries a short return past it; a longer one brakes the rate first, as a driver would.

    Args:
        start_offset: offset at the start.
        start_rate: its rate of change at the start, per s.
        max_acceleration: bound of the second derivative.
        max_jerk: bound of the third derivative.

    Returns:
        the duration in s and the coefficients c0 to c5 of the offset over time.
    """
    side = math.copysign(1.0, start_offset if abs(start_offset) > 1e-3 else start_rate)
    durations = _RECOVERY_MIN_DURATION_S * _RECOVERY_DURATION_GROWTH ** np.arange(
        math.ceil(math.log(_RECOVERY_MAX_DURATION_S / _RECOVERY_MIN_DURATION_S) / math.log(_RECOVERY_DURATION_GROWTH))
        + 1,
    )
    e0, v0, t = start_offset, start_rate, durations[:, None]
    coefficients = np.concatenate(
        [
            np.full_like(t, e0),
            np.full_like(t, v0),
            np.zeros_like(t),
            (-10.0 * e0 - 6.0 * v0 * t) / t**3,
            (15.0 * e0 + 8.0 * v0 * t) / t**4,
            (-6.0 * e0 - 3.0 * v0 * t) / t**5,
        ],
        axis=-1,
    )
    times = np.linspace(0.0, 1.0, 65)[None, :] * t
    c = coefficients[:, :, None]
    offsets = c[:, 0] + c[:, 1] * times + c[:, 3] * times**3 + c[:, 4] * times**4 + c[:, 5] * times**5
    acceleration = 6.0 * c[:, 3] * times + 12.0 * c[:, 4] * times**2 + 20.0 * c[:, 5] * times**3
    jerk = 6.0 * c[:, 3] + 24.0 * c[:, 4] * times + 60.0 * c[:, 5] * times**2
    feasible = (np.abs(acceleration).max(-1) <= max_acceleration) & (np.abs(jerk).max(-1) <= max_jerk)
    if not feasible.any():
        feasible[-1] = True
    crossing = np.maximum(-side * offsets, 0.0).max(-1)
    allowed = feasible & (crossing <= crossing[feasible].min() + _RECOVERY_CROSSING_TOLERANCE_M)
    chosen = int(np.argmax(allowed))
    return float(durations[chosen]), coefficients[chosen]


def reverses(trajectory: jt.Float[torch.Tensor, "poses 3"]) -> bool:
    """
    Whether the logged ego backs up by more than 0.3 m: the recovery is built for an ego that drives forward.

    Args:
        trajectory: logged trajectory poses (x, y, yaw), one every 0.1 s.

    Returns:
        True if the progress along the logged headings falls 0.3 m below its start.
    """
    steps = torch.diff(trajectory[:, :2], dim=0, prepend=trajectory.new_zeros(1, 2))
    forward = steps[:, 0] * torch.cos(trajectory[:, 2]) + steps[:, 1] * torch.sin(trajectory[:, 2])
    return bool(torch.cumsum(forward, dim=0).min() < -_MAX_REVERSE_M)


def recovery_labels(
    trajectory: jt.Float[torch.Tensor, "poses 3"],
    action: jt.Float[torch.Tensor, "steps 2"],
    path: jt.Float[torch.Tensor, "path_points 3"] | None,
    speed_mps: jt.Float[torch.Tensor, ""],
    perturbation: jt.Float[torch.Tensor, 2],
    config: ActionConfig,
) -> tuple[jt.Float[torch.Tensor, "poses 3"], jt.Float[torch.Tensor, "path_points 3"] | None]:
    """
    The trajectory and path of the moved ego driving back to the logged line: the logged ones, moved sideways.

    The moved ego starts beside the logged one by the shift and turned against its heading by the yaw. That offset
    returns to zero along the shortest minimum-jerk profile within the lateral acceleration and jerk bounds, over the
    time the logged speeds take to drive each distance; below a minimum speed over the distance driven at it, so a
    standing ego keeps standing and its path still leads back. The logged line moves sideways by the profile's offset at
    each distance along it and turns by the profile's slope, and every pose and path point sits at its logged distance
    along the moved line. So the labels keep the logged ones' step lengths (the speed profile), spacing, noise and
    consistency: the recovery steers and leaves the speed alone. Past the return they are the logged ones, a little
    further along or behind where the moved line was shorter or longer on a bend.

    Args:
        trajectory: logged trajectory poses (x, y, yaw), one every 0.1 s.
        action: logged normalized (acceleration, curvature) per step, for the logged speeds.
        path: logged path poses (x, y, yaw), or None without a path label.
        speed_mps: ego speed at the anchor.
        perturbation: (lateral shift in m, yaw in rad) of the moved frame.
        config: normalization of the actions.

    Returns:
        the recovery trajectory and path in the moved frame.
    """
    lateral_shift_m, yaw_rad = float(perturbation[0]), float(perturbation[1])

    # The logged speed over the distance driven, from the logged accelerations.
    accelerations = _as_numpy(action[:, 0]) * config.accel_std_mps2 + config.accel_mean_mps2
    speeds = np.maximum(float(speed_mps) + np.concatenate([[0.0], np.cumsum(accelerations * STEP_S)]), 0.0)
    driven_m = np.concatenate([[0.0], np.cumsum(speeds[:-1] * STEP_S + accelerations * STEP_S**2 / 2.0)])
    driven_m = np.maximum.accumulate(np.maximum(driven_m, 0.0))

    def rolls(poses: npt.NDArray[np.float64], is_path: bool) -> npt.NDArray[np.bool_]:
        """
        Which poses the ego drives forward to: the line through them is the line it drives.

        A trajectory pose counts if it lies further along the headings than every pose before it. A standing ego's
        logged position jitters by millimetres and may roll back; those poses lie off that line. Path points lie a
        metre apart and all count, but for a repeated one.
        """
        steps = np.diff(poses[:, :2], axis=0, prepend=np.zeros((1, 2)))
        if is_path:
            return np.hypot(steps[:, 0], steps[:, 1]) > _MIN_STEP_M
        progress = np.cumsum(steps[:, 0] * np.cos(poses[:, 2]) + steps[:, 1] * np.sin(poses[:, 2]))
        furthest_before = np.maximum.accumulate(np.concatenate([[0.0], progress[:-1]]))
        return progress > furthest_before + _MIN_STEP_M

    def along(
        points: npt.NDArray[np.float64],
        start: npt.NDArray[np.float64],
        rolling: npt.NDArray[np.bool_],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        The line from the start through the rolling points, measured along itself: each point's distance along it (a
        point off the line gets that of the last rolling point before it), and the distances of the line's nodes, the
        start first.
        """
        line = np.concatenate([start[None], points[rolling]])
        segments = np.diff(line, axis=0)
        # A hair more per node keeps the distances rising strictly, so the line can be read at any distance.
        line_arcs = np.concatenate([[0.0], np.cumsum(np.hypot(segments[:, 0], segments[:, 1]) + 1e-9)])
        return line_arcs[np.cumsum(rolling)], line_arcs

    logged = _as_numpy(trajectory)
    logged_path = _as_numpy(path) if path is not None else None
    length_m = float(along(logged[:, :2], np.zeros(2), rolls(logged, is_path=False))[1][-1]) + 1.0
    if logged_path is not None:
        path_length_m = float(along(logged_path[:, :2], np.zeros(2), rolls(logged_path, is_path=True))[1][-1])
        length_m = max(length_m, path_length_m + 1.0)

    # The offset profile over the distance driven, and its slope per m.
    table_m = np.arange(0.0, length_m + 2.0 * _RECOVERY_TABLE_STEP_M, _RECOVERY_TABLE_STEP_M)
    table_speeds = np.maximum(_RECOVERY_MIN_SPEED_MPS, np.interp(table_m, driven_m, speeds))
    table_times = np.concatenate([[0.0], np.cumsum(np.diff(table_m) * 2.0 / (table_speeds[1:] + table_speeds[:-1]))])
    duration, coefficients = _minimum_jerk(
        lateral_shift_m,
        table_speeds[0] * math.tan(yaw_rad),
        RECOVERY_MAX_LATERAL_ACCEL_MPS2,
        RECOVERY_MAX_LATERAL_JERK_MPS3,
    )
    returning = table_times < duration
    table_offsets = np.where(returning, np.polynomial.polynomial.polyval(table_times, coefficients), 0.0)
    rates = np.polynomial.polynomial.polyval(table_times, np.polynomial.polynomial.polyder(coefficients))
    table_slopes = np.where(returning, rates / table_speeds, 0.0)

    def moved(poses: npt.NDArray[np.float64], is_path: bool) -> torch.Tensor:
        """The logged poses on the line moved sideways by the profile, at their logged distances, in the moved frame."""
        directions = poses[:, 2]
        if is_path:
            # A path point's stored heading can be off its line near a standstill; its neighbours give the line.
            line = np.concatenate([np.zeros((1, 2)), poses[:, :2]])
            ahead = np.concatenate([line[2:], line[-1:]]) - line[:-1]
            directions = np.arctan2(ahead[:, 1], ahead[:, 0])
        rolling = rolls(poses, is_path)
        arcs, _ = along(poses[:, :2], np.zeros(2), rolling)
        normals = np.stack([-np.sin(directions), np.cos(directions)], axis=-1)
        nodes = poses[:, :2] + np.interp(arcs, table_m, table_offsets)[:, None] * normals
        # The moved line starts at the moved ego, which sits beside the logged ego by the shift, turned by the yaw.
        start = np.array([0.0, lateral_shift_m])
        all_headings: npt.NDArray[np.float64] = np.unwrap(
            np.concatenate([[yaw_rad], poses[:, 2] + np.arctan(np.interp(arcs, table_m, table_slopes))]),
        ).astype(np.float64)
        node_headings = all_headings[1:]
        # The moved line runs through the nodes of the poses the logged ego drives forward to.
        node_arcs, line_arcs = along(nodes, start, rolling)
        line_points = np.concatenate([start[None], nodes[rolling]])
        line_headings = np.concatenate([all_headings[:1], node_headings[rolling]])

        def on_line(distances: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            """Point and heading of the moved line at distances along it; straight on past its end."""
            beyond = np.maximum(distances - line_arcs[-1], 0.0)
            return (
                np.stack(
                    [
                        np.interp(distances, line_arcs, line_points[:, 0]) + beyond * math.cos(line_headings[-1]),
                        np.interp(distances, line_arcs, line_points[:, 1]) + beyond * math.sin(line_headings[-1]),
                    ],
                    axis=-1,
                ),
                np.interp(distances, line_arcs, line_headings),
            )

        # Each pose sits on the moved line at its logged distance, which on a bend is not its node's: the moved line
        # is shorter inside. What a node is off the line at its own distance, a standing ego's jitter, rolling back
        # or creep, comes on top unchanged.
        logged_points, logged_headings = on_line(arcs)
        own_points, own_headings = on_line(node_arcs)
        points = logged_points + (nodes - own_points)
        headings = logged_headings + (node_headings - own_headings)
        moved_points, moved_headings = in_moved_frame(
            torch.as_tensor(points),
            torch.as_tensor(headings),
            perturbation.double(),
        )
        moved_headings = torch.remainder(moved_headings + torch.pi, 2.0 * torch.pi) - torch.pi
        return torch.cat([moved_points, moved_headings[:, None]], dim=-1)

    recovery_trajectory = moved(logged, is_path=False).to(trajectory.dtype)
    recovery_path = None
    if path is not None and logged_path is not None:
        recovery_path = moved(logged_path, is_path=True).to(path.dtype)
    return recovery_trajectory, recovery_path


def moved_bev_semantic(
    wide_bev_semantic: jt.UInt8[torch.Tensor, "wide_height wide_width"],
    perturbation: jt.Float[torch.Tensor, 2],
    config: BevPolicyConfig,
    wide_min_x_m: float,
    wide_min_y_m: float,
) -> jt.UInt8[torch.Tensor, "height width"]:
    """
    Cuts the BEV semantic raster of the moved frame out of the wider raster of the logged frame.

    Args:
        wide_bev_semantic: class raster of the logged frame, column = x and row = y, from the wide minimum corner.
        perturbation: (lateral shift in m, yaw in rad) of the moved frame.
        config: BEV policy config, whose BEV grid is cut out.
        wide_min_x_m: x of the wide raster's first column.
        wide_min_y_m: y of the wide raster's first row.

    Returns:
        the class at the centre of every pixel of the moved frame's raster.
    """
    grid = config.lidar_config
    pixels_per_meter = grid.bev_pixels_per_meter
    moved_x_m = grid.bev_min_x_m + (torch.arange(grid.bev_width_pixel) + 0.5) / pixels_per_meter
    moved_y_m = grid.bev_min_y_m + (torch.arange(grid.bev_height_pixel) + 0.5) / pixels_per_meter
    lateral_shift_m, yaw_rad = float(perturbation[0]), float(perturbation[1])
    cos, sin = math.cos(yaw_rad), math.sin(yaw_rad)
    logged_x_m = cos * moved_x_m[None, :] - sin * moved_y_m[:, None]
    logged_y_m = sin * moved_x_m[None, :] + cos * moved_y_m[:, None] + lateral_shift_m
    wide_height, wide_width = wide_bev_semantic.shape
    columns = torch.floor((logged_x_m - wide_min_x_m) * pixels_per_meter).long().clamp(0, wide_width - 1)
    rows = torch.floor((logged_y_m - wide_min_y_m) * pixels_per_meter).long().clamp(0, wide_height - 1)
    return wide_bev_semantic[rows, columns]


def _clearances(
    poses: npt.NDArray[np.float64],
    boxes: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """
    The gap between the ego's footprint at each pose and each box, the boxes moving on at their speed.

    The gap is the largest separation along the four axes of the two rectangles: exact for rectangles side by side or
    one behind the other, a lower bound corner to corner, negative by the overlap when they intersect.

    Args:
        poses: (x, y, yaw) of the ego's rear axle, pose k at (k + 1) x 0.1 s.
        boxes: (x, y, yaw, length, width, label, speed) per box at the anchor, in the poses' frame.

    Returns:
        the gap in m per pose and box.
    """
    num_poses = len(poses)
    times_s = (np.arange(num_poses)[:, None] + 1.0) * STEP_S
    box_headings = boxes[None, :, BoundingBoxSE2Index.YAW]
    travelled_m = boxes[None, :, BOX_SPEED_COLUMN] * times_s
    box_x = boxes[None, :, BoundingBoxSE2Index.X] + travelled_m * np.cos(box_headings)
    box_y = boxes[None, :, BoundingBoxSE2Index.Y] + travelled_m * np.sin(box_headings)
    ego_headings = poses[:, None, 2]
    delta_x = box_x - (poses[:, None, 0] + _EGO_CENTER_AHEAD_M * np.cos(ego_headings))
    delta_y = box_y - (poses[:, None, 1] + _EGO_CENTER_AHEAD_M * np.sin(ego_headings))
    half_lengths = boxes[None, :, BoundingBoxSE2Index.LENGTH] / 2.0
    half_widths = boxes[None, :, BoundingBoxSE2Index.WIDTH] / 2.0
    relative = box_headings - ego_headings
    cos, sin = np.abs(np.cos(relative)), np.abs(np.sin(relative))
    ego_cos, ego_sin = np.cos(ego_headings), np.sin(ego_headings)
    box_cos, box_sin = np.cos(box_headings), np.sin(box_headings)
    gaps = [
        # Along and across the ego.
        np.abs(delta_x * ego_cos + delta_y * ego_sin) - (_EGO_HALF_LENGTH_M + half_lengths * cos + half_widths * sin),
        np.abs(delta_y * ego_cos - delta_x * ego_sin) - (_EGO_HALF_WIDTH_M + half_lengths * sin + half_widths * cos),
        # Along and across the box.
        np.abs(delta_x * box_cos + delta_y * box_sin)
        - (half_lengths + _EGO_HALF_LENGTH_M * cos + _EGO_HALF_WIDTH_M * sin),
        np.abs(delta_y * box_cos - delta_x * box_sin)
        - (half_widths + _EGO_HALF_LENGTH_M * sin + _EGO_HALF_WIDTH_M * cos),
    ]
    return np.max(np.stack(gaps), axis=0)


def comes_closer_to_agents(
    recovery_trajectory: jt.Float[torch.Tensor, "poses 3"],
    trajectory: jt.Float[torch.Tensor, "poses 3"],
    boxes: jt.Float[torch.Tensor, "num_boxes columns"],
    perturbation: jt.Float[torch.Tensor, 2],
) -> bool:
    """
    Whether the recovery passes another agent closer than the logged drive does and closer than drivers keep.

    Such a label would teach a tight pass or a drive through a box, so the perturbation is not used.

    Args:
        recovery_trajectory: recovery poses in the moved frame.
        trajectory: logged poses in the logged frame.
        boxes: (x, y, yaw, length, width, label, speed) per box in the logged frame.
        perturbation: (lateral shift in m, yaw in rad) of the moved frame.

    Returns:
        True if at any step of the horizon the recovery's gap to a box is below the minimum clearance and below the
        logged drive's gap to that box.
    """
    if len(boxes) == 0:
        return False
    steps = slice(0, _CLEARANCE_HORIZON_STEPS)
    logged_gaps = _clearances(_as_numpy(trajectory)[steps], _as_numpy(boxes))
    recovery_gaps = _clearances(_as_numpy(recovery_trajectory)[steps], _as_numpy(moved_boxes(boxes, perturbation)))
    closer = (recovery_gaps < _MIN_CLEARANCE_M) & (recovery_gaps < logged_gaps - _CLEARANCE_TOLERANCE_M)
    return bool(closer.any())


def moved_boxes(
    boxes: jt.Float[torch.Tensor, "num_boxes columns"],
    perturbation: jt.Float[torch.Tensor, 2],
) -> jt.Float[torch.Tensor, "num_boxes columns"]:
    """
    Re-expresses stored boxes of the logged frame in the moved one.

    Args:
        boxes: (x, y, yaw, length, width, label, speed) per box in the logged frame.
        perturbation: (lateral shift in m, yaw in rad) of the moved frame.

    Returns:
        the boxes in the moved frame.
    """
    centers, yaws = in_moved_frame(
        boxes[:, [BoundingBoxSE2Index.X, BoundingBoxSE2Index.Y]],
        boxes[:, BoundingBoxSE2Index.YAW],
        perturbation,
    )
    moved = boxes.clone()
    moved[:, BoundingBoxSE2Index.X] = centers[:, 0]
    moved[:, BoundingBoxSE2Index.Y] = centers[:, 1]
    moved[:, BoundingBoxSE2Index.YAW] = yaws
    return moved


def center_net_labels(
    boxes: jt.Float[torch.Tensor, "num_boxes columns"],
    config: BevPolicyConfig,
    has_box_annotations: jt.Bool[torch.Tensor, ""],
) -> CenterNetLabels:
    """
    Rasterizes stored boxes into CenterNet label maps on the down-sampled BEV raster, like the BEV label builder.

    Args:
        boxes: (x, y, yaw, length, width, label, speed) per box in the BEV frame.
        config: BEV policy config.
        has_box_annotations: whether the source annotates boxes.

    Returns:
        the CenterNet labels; boxes of no detection class or off the raster are skipped.
    """
    down = config.bev_semantic_config.bev_downsample_factor
    height = config.lidar_config.bev_height_pixel // down
    width = config.lidar_config.bev_width_pixel // down
    pixels_per_meter = config.lidar_config.bev_pixels_per_meter / down
    label_to_class = {
        label: class_idx
        for class_idx, labels in config.box_detection_config.detection_classes.items()
        for label in labels
    }

    heatmap = np.zeros((config.box_detection_config.num_box_classes, height, width), dtype=np.float32)
    wh = np.zeros((2, height, width), dtype=np.float32)
    offset = np.zeros((2, height, width), dtype=np.float32)
    yaw = np.zeros((2, height, width), dtype=np.float32)
    velocity = np.zeros((1, height, width), dtype=np.float32)
    pixel_weight = np.zeros((2, height, width), dtype=np.float32)
    num_boxes = 0

    for box in np.asarray(boxes, dtype=np.float64):
        class_idx = label_to_class.get(DefaultBoxDetectionLabel(int(box[BOX_LABEL_COLUMN])))
        if class_idx is None:
            continue
        col = (box[BoundingBoxSE2Index.X] - config.lidar_config.bev_min_x_m) * pixels_per_meter
        row = (box[BoundingBoxSE2Index.Y] - config.lidar_config.bev_min_y_m) * pixels_per_meter
        col_idx, row_idx = math.floor(col), math.floor(row)
        if not (0 <= col_idx < width and 0 <= row_idx < height):
            continue

        length_px = box[BoundingBoxSE2Index.LENGTH] * pixels_per_meter
        width_px = box[BoundingBoxSE2Index.WIDTH] * pixels_per_meter
        radius = max(1, gaussian_radius([width_px, length_px], _CENTER_NET_GAUSSIAN_MIN_OVERLAP))
        gen_gaussian_target(heatmap[class_idx], [col_idx, row_idx], radius)

        wh[:, row_idx, col_idx] = (length_px, width_px)
        offset[:, row_idx, col_idx] = (col - col_idx, row - row_idx)
        box_yaw = float(box[BoundingBoxSE2Index.YAW])
        yaw[:, row_idx, col_idx] = (math.sin(box_yaw), math.cos(box_yaw))
        velocity[0, row_idx, col_idx] = box[BOX_SPEED_COLUMN]
        pixel_weight[:, row_idx, col_idx] = 1.0
        num_boxes += 1

    return CenterNetLabels(
        center_net_heatmap=torch.as_tensor(heatmap),
        center_net_wh=torch.as_tensor(wh),
        center_net_offset=torch.as_tensor(offset),
        center_net_yaw=torch.as_tensor(yaw),
        center_net_pixel_weight=torch.as_tensor(pixel_weight),
        center_net_avg_factor=torch.tensor(num_boxes, dtype=torch.float32),
        center_net_has_box_annotations=has_box_annotations,
        center_net_velocity=torch.as_tensor(velocity) if config.box_detection_config.predict_box_velocity else None,
    )


# The perturbation's bounds. The frozen BEV reads the logged images from the moved frame. Probed on held-out nuPlan and
# NuRec frames, roads and vehicles stay in place over 1 m and 7 deg, but half of the lane centerlines are lost along
# shift / 0.6 m + yaw / 3.5 deg = 1, so draws stay inside that line. A baseline's closed-loop drift before failures
# sets the bounds: the shift is the 75th percentile of the offset at speed on NuRec, the yaw rule matches the 90th
# percentile of the heading error from 20 to 100 km/h. Below the gate speed nothing is perturbed (nuPlan's urban
# speeds, where the first recovery runs lost road keeping); the magnitude grows linearly to full at FULL_SPEED_MPS.
MIN_SPEED_MPS = 20.0 / 3.6
FULL_SPEED_MPS = 40.0 / 3.6
# The shift bound grows linearly from LOW_SPEED_SHIFT_M at FULL_SPEED_MPS to HIGH_SPEED_SHIFT_M at HIGH_SPEED_MPS.
LOW_SPEED_SHIFT_M = 0.5
HIGH_SPEED_SHIFT_M = 0.6
HIGH_SPEED_MPS = 50.0 / 3.6
# Yaw bound: min(MAX_YAW_DEG, asin(MAX_LATERAL_SPEED_MPS / speed)), the turned ego drifting sideways no faster.
MAX_YAW_DEG = 3.5
MAX_LATERAL_SPEED_MPS = 0.45
# Joint bound: |shift| / JOINT_SHIFT_M + |yaw| / JOINT_YAW_DEG <= 1.
JOINT_SHIFT_M = 0.6
JOINT_YAW_DEG = 3.5
# Uniform draws in the bounding box until one lies inside the joint bound; the corners outside it are half of the box
# at most, so 32 tries all fail with a probability below 1e-9.
_MAX_TRIES = 32


def speed_bounds(speed_mps: float) -> tuple[float, float]:
    """
    The shift and yaw bounds at a speed, before the joint bound.

    Args:
        speed_mps: the sample's logged speed.

    Returns:
        the largest shift in m and the largest yaw in rad; both 0 below the gate speed.
    """
    if speed_mps < MIN_SPEED_MPS:
        return 0.0, 0.0
    ramp = min((speed_mps - MIN_SPEED_MPS) / (FULL_SPEED_MPS - MIN_SPEED_MPS), 1.0)
    growth = min(max((speed_mps - FULL_SPEED_MPS) / (HIGH_SPEED_MPS - FULL_SPEED_MPS), 0.0), 1.0)
    shift_m = LOW_SPEED_SHIFT_M + growth * (HIGH_SPEED_SHIFT_M - LOW_SPEED_SHIFT_M)
    yaw_rad = min(math.radians(MAX_YAW_DEG), math.asin(min(MAX_LATERAL_SPEED_MPS / speed_mps, 1.0)))
    return ramp * shift_m, ramp * yaw_rad


def draw_camera_rotate_shift(speed_mps: float, probability: float) -> jt.Float[torch.Tensor, 2]:
    """
    Draws one sample's perturbation, uniform over the speed's bounds cut by the joint bound.

    Args:
        speed_mps: the sample's logged speed.
        probability: probability that the sample is perturbed at all; the rest keep the logged frame.

    Returns:
        (lateral shift in m, yaw in rad) of the moved BEV frame in the logged one.
    """
    # One generator per process, seeded by the OS: forked loader workers would otherwise repeat each other's draws.
    process_id = os.getpid()
    if process_id not in _generators:
        _generators[process_id] = torch.Generator().manual_seed(int.from_bytes(os.urandom(7), "little"))
    generator = _generators[process_id]
    shift_m, yaw_rad = speed_bounds(speed_mps)
    if not (shift_m or yaw_rad) or float(torch.rand(1, generator=generator)) >= probability:
        return torch.zeros(2)
    joint_yaw_rad = math.radians(JOINT_YAW_DEG)
    for _ in range(_MAX_TRIES):
        draw = (2.0 * torch.rand(2, generator=generator) - 1.0) * torch.tensor([shift_m, yaw_rad])
        if abs(float(draw[0])) / JOINT_SHIFT_M + abs(float(draw[1])) / joint_yaw_rad <= 1.0:
            return draw
    return torch.zeros(2)


# Every camera row's BEV semantic raster past the BEV grid and every box of the scene at that row's time, in the anchor's
# BEV frame, oldest row first and the current one last: the rasters stacked top to bottom, the boxes with their camera
# row in a leading column.
WIDE_BEV_SEMANTIC = "bev_semantic_wide"
AGENT_BOXES = "agent_boxes"


def camera_row_boxes(
    stored_boxes: jt.Float[torch.Tensor, "num_boxes row_and_columns"],
    row: int,
) -> jt.Float[torch.Tensor, "num_row_boxes columns"]:
    """
    One camera row's boxes of the stored list, without the row column.

    Args:
        stored_boxes: every camera row's boxes, the row in the leading column.
        row: the camera row, 0 the oldest.

    Returns:
        the row's boxes, NUM_BOX_COLUMNS per box.
    """
    return stored_boxes[stored_boxes[:, 0] == row, 1:]


# The stored BEV labels reach this far past the BEV grid, so a moved frame's grid still lies inside them.
WIDE_MARGIN_X_M = 4.0
WIDE_MARGIN_Y_M = 8.0


@dataclass(frozen=True, kw_only=True)
class RotateShiftFeatures(BevCameraGeometryFeatures):
    """A BEV policy's camera inputs with the rotate-shift the sample was built under."""

    # Lateral shift in m and yaw in rad of the BEV frame against the logged ego; zeros for an unperturbed sample.
    camera_rotate_shift: jt.Float[torch.Tensor, "*batch 2"]


@dataclass(frozen=True)
class RotateShiftLabels(BevLabels):
    """A BEV policy's labels with the planning labels of the moved ego next to the logged ones."""

    # The trajectory, action and path the moved ego should drive; the logged ones stay for the session cache.
    recovery_trajectory: jt.Float[torch.Tensor, "*batch poses columns"] | None = None
    recovery_action: jt.Float[torch.Tensor, "*batch poses 2"] | None = None
    recovery_path: jt.Float[torch.Tensor, "*batch path_points 3"] | None = None
    # Every camera row's BEV semantic raster past the BEV grid and boxes (see AGENT_BOXES), set only when built from the
    # scene, for the store.
    bev_semantic_wide: jt.UInt8[torch.Tensor, "rows_wide_height wide_width"] | None = field(
        default=None,
        metadata={PER_SAMPLE: True},
    )
    agent_boxes: jt.Float[torch.Tensor, "num_boxes row_and_columns"] | None = field(
        default=None,
        metadata={PER_SAMPLE: True},
    )


def recovery_planning_labels(labels: BevLabels) -> BevLabels:
    """
    Puts the moved ego's planning labels in place of the logged ones.

    Args:
        labels: batched labels from build_labels.

    Returns:
        the labels the heads are scored against.
    """
    if not isinstance(labels, RotateShiftLabels) or labels.recovery_trajectory is None:
        return labels
    return replace(
        labels,
        trajectory=labels.recovery_trajectory,
        action=labels.recovery_action,
        path=labels.recovery_path,
    )


def _detr_columns(
    boxes: jt.Float[torch.Tensor, "num_boxes columns"],
    config: BevPolicyConfig,
) -> tuple[jt.Float[torch.Tensor, "num_detected 6"], jt.Int64[torch.Tensor, " num_detected"], torch.Tensor]:
    """
    The stored boxes of a detection class as the DETR decoder's (x, y, length, width, yaw, speed), their classes and
    their track numbers.

    Args:
        boxes: stored boxes, NUM_BOX_COLUMNS per row.
        config: BEV policy config.

    Returns:
        the boxes, classes and track numbers; boxes of no detection class drop.
    """
    labels = boxes[:, BOX_LABEL_COLUMN].long()
    # Detection class per box label; -1 for the labels of no class.
    label_to_class = torch.full((int(labels.max()) + 1 if len(labels) else 1,), -1, dtype=torch.int64)
    for class_index, class_labels in config.box_detection_config.detection_classes.items():
        for label in class_labels:
            if int(label) < len(label_to_class):
                label_to_class[int(label)] = class_index
    classes = label_to_class[labels]
    detected = classes >= 0
    columns: list[int] = [
        BoundingBoxSE2Index.X,
        BoundingBoxSE2Index.Y,
        BoundingBoxSE2Index.LENGTH,
        BoundingBoxSE2Index.WIDTH,
        BoundingBoxSE2Index.YAW,
        BOX_SPEED_COLUMN,
    ]
    return boxes[detected][:, columns].float(), classes[detected], boxes[detected][:, BOX_TRACK_COLUMN].long()


def image_detr_labels_from_boxes(
    row_boxes: list[jt.Float[torch.Tensor, "_ columns"]],
    has_box_annotations: jt.Bool[torch.Tensor, ""],
    camera_geometry: dict[str, torch.Tensor],
    config: BevPolicyConfig,
) -> DetrBoxLabels:
    """
    The image DETR decoder's targets from the stored boxes, so they reach past the BEV grid, unlike the CenterNet maps.

    By image_detr_config.frames: the current row's seen boxes (current); every row's own seen boxes, each row's slots
    nearest first (per_frame); or one slot per agent seen in any row, its box in every row that sees it and no object
    in the others, the agents nearest first at their latest seen row (tube). A box without a track is an agent of its
    own.

    Args:
        row_boxes: every camera row's boxes, oldest first, in the frame of camera_from_bev.
        has_box_annotations: whether the source annotates boxes.
        camera_geometry: the sample's camera_from_bev and camera_model, every row's.
        config: BEV policy config.

    Returns:
        the padded labels, one frame for current, one per camera row otherwise.
    """
    frames = config.image_detr_config.frames
    rows = [(row, *_detr_columns(boxes, config)) for row, boxes in enumerate(row_boxes)]
    if frames == DetrFrames.current:
        rows = rows[-1:]
    seen_rows: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for row, boxes, classes, tracks in rows:
        seen = seen_detr_boxes(boxes, camera_geometry, config, row)
        seen_rows.append((row, boxes[seen], classes[seen], tracks[seen]))
    if frames != DetrFrames.tube:
        slots = [padded_detr_slots(boxes, classes, config) for _, boxes, classes, _ in seen_rows]
        return DetrBoxLabels(
            detr_box_classes=torch.stack([classes for classes, _ in slots]),
            detr_boxes=torch.stack([boxes for _, boxes in slots]),
            detr_has_box_annotations=has_box_annotations,
        )
    # One agent per track; a box without one is an agent of its own, numbered below every track.
    agents: dict[int, dict[int, tuple[torch.Tensor, int]]] = {}
    untracked = -2
    for row, boxes, classes, tracks in seen_rows:
        row_classes, row_tracks = [int(value) for value in classes], [int(value) for value in tracks]
        for box, box_class, track in zip(boxes, row_classes, row_tracks, strict=True):
            if track < 0:
                track, untracked = untracked, untracked - 1
            agents.setdefault(track, {})[row] = (box, box_class)
    # Nearest first at the agent's latest seen row.
    order = sorted(agents, key=lambda track: float(torch.hypot(*agents[track][max(agents[track])][0][:2])))
    num_rows, num_slots = len(row_boxes), config.box_detection_config.max_num_boxes
    classes_out = torch.full((num_rows, num_slots), config.box_detection_config.num_box_classes, dtype=torch.int64)
    boxes_out = torch.zeros(num_rows, num_slots, 6)
    for slot, track in enumerate(order[:num_slots]):
        for row, (box, box_class) in agents[track].items():
            classes_out[row, slot] = box_class
            boxes_out[row, slot] = box
    return DetrBoxLabels(
        detr_box_classes=classes_out,
        detr_boxes=boxes_out,
        detr_has_box_annotations=has_box_annotations,
    )


def moved_navigation(
    features: BevCameraGeometryFeatures,
    navigation: NavigationConditioning,
) -> NavigationConditioning:
    """
    Re-expresses the target points in the frame the features were built in.

    Args:
        features: batched features from build_features.
        navigation: batched navigation conditioning in the logged frame.

    Returns:
        the navigation conditioning in the features' frame.
    """
    if not isinstance(features, RotateShiftFeatures):
        return navigation
    target_points, target_point_headings = in_moved_frame(
        navigation.target_points,
        navigation.target_point_headings,
        features.camera_rotate_shift.to(navigation.target_points.dtype),
    )
    return NavigationConditioning(target_points=target_points, target_point_headings=target_point_headings)


def boxes_with_lidar_points(
    boxes: jt.Float[torch.Tensor, "num_boxes columns"],
    min_lidar_points: int,
) -> jt.Float[torch.Tensor, "kept columns"]:
    """
    The stored boxes with at least min_lidar_points LiDAR points inside, and those of a log without LiDAR.

    Args:
        boxes: stored boxes, NUM_BOX_COLUMNS per row.
        min_lidar_points: the fewest points a kept box holds; 0 keeps every box.

    Returns:
        the kept boxes.
    """
    if min_lidar_points <= 0:
        return boxes
    points = boxes[:, BOX_LIDAR_POINTS_COLUMN]
    return boxes[(points < 0) | (points >= min_lidar_points)]
