# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

import numpy as np

from py123d_garage.evaluation.carla.mpc import TrajectoryMpc

OFFSETS_US = [100_000 * (index + 1) for index in range(30)]
TIMES_S = np.array(OFFSETS_US) / 1e6


def _mpc() -> TrajectoryMpc:
    return TrajectoryMpc("vehicle.lincoln.mkz", OFFSETS_US, tick_s=0.05)


def test_keeps_straight_and_holds_speed_on_a_straight_trajectory() -> None:
    trajectory = np.stack([5.0 * TIMES_S, np.zeros_like(TIMES_S)], axis=1)
    steer, throttle, brake = _mpc().step(trajectory, speed=5.0, gear=1)
    assert abs(steer) < 0.01
    assert throttle > 0.0
    assert brake == 0.0


def test_steers_left_for_a_trajectory_that_curves_left() -> None:
    radius_m, speed = 20.0, 5.0
    angle = speed * TIMES_S / radius_m
    trajectory = np.stack([radius_m * np.sin(angle), radius_m * (1.0 - np.cos(angle))], axis=1)
    steer, _, _ = _mpc().step(trajectory, speed=speed, gear=1)
    # CARLA steers left for negative values.
    assert steer < -0.05


def test_brakes_for_a_trajectory_slower_than_the_vehicle() -> None:
    trajectory = np.stack([2.0 * TIMES_S, np.zeros_like(TIMES_S)], axis=1)
    _, throttle, brake = _mpc().step(trajectory, speed=8.0, gear=2)
    assert throttle == 0.0
    assert brake > 0.0


def test_holds_the_brake_for_a_standing_trajectory_at_rest() -> None:
    trajectory = np.zeros((len(OFFSETS_US), 2))
    assert _mpc().step(trajectory, speed=0.0, gear=1) == (0.0, 0.0, 1.0)


def test_steering_lookahead_steers_on_the_circle_through_the_lookahead_point() -> None:
    radius_m, speed = 20.0, 5.0
    angle = speed * TIMES_S / radius_m
    trajectory = np.stack([radius_m * np.sin(angle), radius_m * (1.0 - np.cos(angle))], axis=1)
    mpc = TrajectoryMpc("vehicle.lincoln.mkz", OFFSETS_US, tick_s=0.05, steering_lookahead_s=1.0)
    steer, _, _ = mpc.step(trajectory, speed=speed, gear=1)
    curvature_per_steer = mpc._curvature_per_steer_rest + mpc._curvature_per_steer_speed * speed
    assert np.isclose(-steer * curvature_per_steer, 1.0 / radius_m, rtol=0.02)


def test_steering_lookahead_turns_into_a_bend_that_starts_ahead() -> None:
    straight_s = 0.8
    distance_m = 5.0 * TIMES_S
    angle = np.maximum(distance_m - 5.0 * straight_s, 0.0) / 20.0
    trajectory = np.stack(
        [
            np.minimum(distance_m, 5.0 * straight_s) + 20.0 * np.sin(angle),
            20.0 * (1.0 - np.cos(angle)),
        ],
        axis=1,
    )
    lookahead = TrajectoryMpc("vehicle.lincoln.mkz", OFFSETS_US, tick_s=0.05, steering_lookahead_s=1.2)
    steer, _, _ = lookahead.step(trajectory, speed=5.0, gear=1)
    assert steer < -0.01
