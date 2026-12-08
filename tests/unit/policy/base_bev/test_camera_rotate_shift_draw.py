# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The speed-gated perturbation: nothing below the gate, a ramp to full, the joint bound."""

from __future__ import annotations

import math

import pytest
import torch

from py123d_garage.policy.base_bev.camera_rotate_shift import (
    JOINT_SHIFT_M,
    JOINT_YAW_DEG,
    draw_camera_rotate_shift,
    speed_bounds,
)


def test_nothing_below_the_gate() -> None:
    assert speed_bounds(19.0 / 3.6) == (0.0, 0.0)
    assert all(not draw_camera_rotate_shift(19.0 / 3.6, 1.0).any() for _ in range(200))


def test_magnitude_ramps_to_full_at_40_kmh() -> None:
    half_shift_m, half_yaw_rad = speed_bounds(30.0 / 3.6)
    full_shift_m, _ = speed_bounds(40.0 / 3.6)
    assert half_shift_m == pytest.approx(0.25)
    assert full_shift_m == pytest.approx(0.5)
    assert half_yaw_rad == pytest.approx(0.5 * math.asin(0.45 / (30.0 / 3.6)))


def test_shift_grows_to_0p6_m_and_yaw_follows_the_sideways_speed() -> None:
    shift_m, yaw_rad = speed_bounds(100.0 / 3.6)
    assert shift_m == pytest.approx(0.6)
    assert yaw_rad == pytest.approx(math.asin(0.45 / (100.0 / 3.6)))


@pytest.mark.parametrize("speed_kmh", [30.0, 45.0, 60.0, 120.0])
def test_draws_stay_inside_the_speed_bounds_and_the_joint_bound(speed_kmh: float) -> None:
    speed_mps = speed_kmh / 3.6
    shift_m, yaw_rad = speed_bounds(speed_mps)
    draws = torch.stack([draw_camera_rotate_shift(speed_mps, 1.0) for _ in range(2000)])
    assert float(draws[:, 0].abs().max()) <= shift_m + 1e-6
    assert float(draws[:, 1].abs().max()) <= yaw_rad + 1e-6
    joint = draws[:, 0].abs() / JOINT_SHIFT_M + draws[:, 1].abs() / math.radians(JOINT_YAW_DEG)
    assert float(joint.max()) <= 1.0 + 1e-6
    assert float(draws[:, 0].min()) < 0.0 < float(draws[:, 0].max())


def test_share_of_unperturbed_samples() -> None:
    draws = torch.stack([draw_camera_rotate_shift(60.0 / 3.6, 0.5) for _ in range(4000)])
    assert float((draws == 0).all(dim=1).float().mean()) == pytest.approx(0.5, abs=0.04)
