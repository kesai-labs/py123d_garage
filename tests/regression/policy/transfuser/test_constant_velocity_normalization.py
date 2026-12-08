# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from dataclasses import replace
from typing import cast

import pytest
import torch

from py123d_garage.config.schema.policy.base_bev_config import FlowMatchingConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.policy.base_bev.planning_decoder.flow_planning_decoder import FlowPlanningDecoder
from py123d_garage.policy.base_bev.planning_decoder.trajectory_normalization import (
    CONSTANT_VELOCITY_Y_STD_BY_SPEED,
    CONSTANT_VELOCITY_YAW_STD_BY_SPEED,
    POSE_MEAN,
    POSE_STD,
    constant_velocity_scale_by_speed,
)
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from tests.regression.policy.transfuser.test_transfuser_forward import (  # noqa: F401
    _features,
    _labels,
    _navigation,
    config,
)


@pytest.fixture(scope="module")
def anchored_config(config: TransfuserConfig) -> TransfuserConfig:  # noqa: F811
    return replace(
        config,
        planning_config=replace(
            config.planning_config,
            # The anchor alone: the speed-conditional scales and the zero-initialized heads are switched on by the tests.
            flow_config=FlowMatchingConfig(
                constant_velocity_normalization=True,
                speed_conditional_scale=False,
                speed_conditional_scale_lateral=False,
                zero_init_velocity_head=False,
            ),
        ),
    )


@pytest.fixture(scope="module")
def anchored_policy(anchored_config: TransfuserConfig) -> TransfuserPolicy:
    torch.manual_seed(0)
    policy = TransfuserPolicy(PolicyConfig(transfuser_config=anchored_config))
    policy.initialize()
    return policy


def _decoder(policy: TransfuserPolicy) -> FlowPlanningDecoder:
    return cast(FlowPlanningDecoder, policy.planning_decoder)


def test_waypoint_mean_is_the_constant_velocity_rollout(
    anchored_policy: TransfuserPolicy,
    anchored_config: TransfuserConfig,
) -> None:
    decoder = _decoder(anchored_policy)
    speed = torch.tensor([0.0, 10.0, 25.0])
    mean = decoder._waypoint_mean(speed)  # pyright: ignore[reportPrivateUsage]
    times_s = torch.tensor(anchored_config.trajectory_offsets_us, dtype=torch.float32) / 1e6
    num_steps = len(times_s)
    assert mean.shape == (3, num_steps, 3)
    torch.testing.assert_close(mean[..., 0], speed[:, None] * times_s[None, :])
    torch.testing.assert_close(mean[..., 1:], torch.tensor(POSE_MEAN[:num_steps])[None, :, 1:].expand(3, -1, -1))
    pose_scale = cast(torch.Tensor, decoder.pose_scale)
    # The x spread of the deviations from constant velocity is far below the spread of the positions themselves.
    assert torch.all(pose_scale[:, 0] < torch.tensor(POSE_STD[:num_steps])[:, 0])
    torch.testing.assert_close(pose_scale[:, 1:], torch.tensor(POSE_STD[:num_steps])[:, 1:])


def test_normalization_round_trip(anchored_policy: TransfuserPolicy, anchored_config: TransfuserConfig) -> None:
    decoder = _decoder(anchored_policy)
    speed = torch.tensor([3.0, 20.0])
    trajectory = _labels(anchored_config, batch_size=2).trajectory
    assert trajectory is not None
    label = trajectory[:, : len(anchored_config.trajectory_offsets_us), :3]
    mean = decoder._waypoint_mean(speed)  # pyright: ignore[reportPrivateUsage]
    pose_scale = cast(torch.Tensor, decoder.pose_scale)
    torch.testing.assert_close((label - mean) / pose_scale * pose_scale + mean, label)


def test_plain_normalization_keeps_the_dataset_mean(config: TransfuserConfig) -> None:  # noqa: F811
    torch.manual_seed(0)
    plain = replace(
        config,
        planning_config=replace(
            config.planning_config,
            flow_config=replace(
                config.planning_config.flow_config,
                constant_velocity_normalization=False,
                speed_conditional_scale=False,
                speed_conditional_scale_lateral=False,
            ),
        ),
    )
    policy = TransfuserPolicy(PolicyConfig(transfuser_config=plain))
    policy.initialize()
    decoder = _decoder(policy)
    mean = decoder._waypoint_mean(torch.tensor([0.0, 25.0]))  # pyright: ignore[reportPrivateUsage]
    torch.testing.assert_close(mean, cast(torch.Tensor, decoder.pose_mean))


def test_anchored_policy_trains_and_samples(
    anchored_policy: TransfuserPolicy,
    anchored_config: TransfuserConfig,
) -> None:
    features = replace(_features(anchored_config, batch_size=2), velocity=torch.tensor([[5.0], [20.0]]))
    labels = _labels(anchored_config, batch_size=2)
    navigation = _navigation(anchored_config, batch_size=2)
    anchored_policy.train()
    predictions = anchored_policy(features, navigation)
    losses = anchored_policy.compute_loss(labels, predictions)
    assert torch.isfinite(losses["loss_trajectory"])
    losses["loss_trajectory"].backward()
    anchored_policy.eval()
    with torch.no_grad():
        planned = anchored_policy(features, navigation).ego_trajectory_xy
    assert planned.shape[:2] == (2, len(anchored_config.trajectory_offsets_us))
    assert torch.isfinite(planned).all()


@pytest.fixture(scope="module")
def scaled_config(anchored_config: TransfuserConfig) -> TransfuserConfig:
    return replace(
        anchored_config,
        planning_config=replace(
            anchored_config.planning_config,
            flow_config=replace(
                anchored_config.planning_config.flow_config,
                speed_conditional_scale=True,
                zero_init_velocity_head=True,
            ),
        ),
    )


@pytest.fixture(scope="module")
def scaled_policy(scaled_config: TransfuserConfig) -> TransfuserPolicy:
    torch.manual_seed(0)
    policy = TransfuserPolicy(PolicyConfig(transfuser_config=scaled_config))
    policy.initialize()
    return policy


def test_waypoint_scale_interpolates_between_the_speed_knots(
    scaled_policy: TransfuserPolicy,
    scaled_config: TransfuserConfig,
) -> None:
    decoder = _decoder(scaled_policy)
    knots, table = constant_velocity_scale_by_speed(list(scaled_config.trajectory_offsets_us))
    num_steps = len(scaled_config.trajectory_offsets_us)
    rows = torch.tensor(table)
    assert rows.shape == (len(knots), num_steps, 3)
    speed = torch.tensor([knots[0], knots[2], (knots[0] + knots[1]) / 2, -1.0, knots[-1] + 30.0])
    scale = decoder._waypoint_scale(speed)  # pyright: ignore[reportPrivateUsage]
    assert scale.shape == (5, num_steps, 3)
    torch.testing.assert_close(scale[0], rows[0])
    torch.testing.assert_close(scale[1], rows[2])
    torch.testing.assert_close(scale[2], (rows[0] + rows[1]) / 2)
    torch.testing.assert_close(scale[3], rows[0])
    torch.testing.assert_close(scale[4], rows[-1])
    # Standing still the deviations spread far less than over all speeds; y and yaw keep the dataset std.
    assert torch.all(rows[0, :, 0] < cast(torch.Tensor, decoder.pose_scale)[:, 0])
    torch.testing.assert_close(
        rows[:, :, 1:],
        torch.tensor(POSE_STD[:num_steps])[None, :, 1:].expand(len(knots), -1, -1),
    )


def test_scaled_normalization_round_trip(scaled_policy: TransfuserPolicy, scaled_config: TransfuserConfig) -> None:
    decoder = _decoder(scaled_policy)
    speed = torch.tensor([0.0, 4.0, 20.0])
    trajectory = _labels(scaled_config, batch_size=3).trajectory
    assert trajectory is not None
    label = trajectory[:, : len(scaled_config.trajectory_offsets_us), :3]
    mean = decoder._waypoint_mean(speed)  # pyright: ignore[reportPrivateUsage]
    scale = decoder._waypoint_scale(speed)  # pyright: ignore[reportPrivateUsage]
    torch.testing.assert_close((label - mean) / scale * scale + mean, label)


def test_zero_init_first_plan_is_the_constant_velocity_rollout(
    scaled_policy: TransfuserPolicy,
    scaled_config: TransfuserConfig,
) -> None:
    decoder = _decoder(scaled_policy)
    assert not decoder.wp_decoder.weight.abs().any()
    speed = torch.tensor([[0.0], [12.0]])
    features = replace(_features(scaled_config, batch_size=2), velocity=speed)
    scaled_policy.eval()
    with torch.no_grad():
        planned = scaled_policy(features, _navigation(scaled_config, batch_size=2)).ego_trajectory_xy
    expected = decoder._waypoint_mean(speed.view(-1))[..., :2]  # pyright: ignore[reportPrivateUsage]
    torch.testing.assert_close(planned, expected)


def test_scaled_policy_trains(scaled_policy: TransfuserPolicy, scaled_config: TransfuserConfig) -> None:
    features = replace(_features(scaled_config, batch_size=2), velocity=torch.tensor([[0.0], [20.0]]))
    labels = _labels(scaled_config, batch_size=2)
    scaled_policy.train()
    losses = scaled_policy.compute_loss(labels, scaled_policy(features, _navigation(scaled_config, batch_size=2)))
    assert torch.isfinite(losses["loss_trajectory"])
    losses["loss_trajectory"].backward()
    grad = _decoder(scaled_policy).wp_decoder.weight.grad
    assert grad is not None
    assert grad.abs().sum() > 0


def test_speed_conditional_scale_needs_the_anchor(config: TransfuserConfig) -> None:  # noqa: F811
    unanchored = replace(
        config,
        planning_config=replace(
            config.planning_config,
            flow_config=FlowMatchingConfig(
                constant_velocity_normalization=False,
                speed_conditional_scale=True,
                speed_conditional_scale_lateral=False,
            ),
        ),
    )
    with pytest.raises(ValueError, match="constant_velocity_normalization"):
        TransfuserPolicy(PolicyConfig(transfuser_config=unanchored)).initialize()


def test_lateral_scale_by_speed_takes_y_and_yaw_from_the_speed_tables(anchored_config: TransfuserConfig) -> None:
    offsets_us = list(anchored_config.trajectory_offsets_us)
    num_steps = len(offsets_us)
    knots, shared = constant_velocity_scale_by_speed(offsets_us)
    lateral_knots, lateral = constant_velocity_scale_by_speed(offsets_us, lateral=True)
    assert lateral_knots == knots
    for knot_index in range(len(knots)):
        assert [row[0] for row in lateral[knot_index]] == [row[0] for row in shared[knot_index]]
        assert [row[1] for row in shared[knot_index]] == [y for _, y, _ in POSE_STD[:num_steps]]
        assert [row[1] for row in lateral[knot_index]] == CONSTANT_VELOCITY_Y_STD_BY_SPEED[knot_index][:num_steps]
        assert [row[2] for row in lateral[knot_index]] == CONSTANT_VELOCITY_YAW_STD_BY_SPEED[knot_index][:num_steps]
    # Standing still, a sideways or turning offset at 1 s is far smaller than over all speeds.
    assert lateral[0][9][1] < shared[0][9][1] / 10
    assert lateral[0][9][2] < shared[0][9][2] / 10


def test_lateral_scale_needs_the_speed_conditional_scale(anchored_config: TransfuserConfig) -> None:
    lateral_config = replace(
        anchored_config,
        planning_config=replace(
            anchored_config.planning_config,
            flow_config=FlowMatchingConfig(
                constant_velocity_normalization=True,
                speed_conditional_scale=False,
                speed_conditional_scale_lateral=True,
            ),
        ),
    )
    with pytest.raises(ValueError, match="speed_conditional_scale_lateral"):
        TransfuserPolicy(PolicyConfig(transfuser_config=lateral_config)).initialize()
