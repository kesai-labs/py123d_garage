# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The target points the planner reads: lateral noise along the route normal, dropout, in training only."""

from __future__ import annotations

import pytest
import torch

from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.config.schema.policy.base_bev_config import PlanningConditioningConfig
from py123d_garage.policy.base_bev.base_bev_policy import conditioned_target_points

_BATCH = 4096
_DISTANCES_M = [40.0, 60.0, 80.0]


def _navigation(points: list[list[float]], heading: float, batch_size: int = _BATCH) -> NavigationConditioning:
    target_points = torch.tensor([points]).expand(batch_size, len(points), 2).clone()
    return NavigationConditioning(
        target_points=target_points,
        target_point_headings=torch.full((batch_size, len(points)), heading),
    )


def _three_points() -> NavigationConditioning:
    return _navigation([[40.0, 0.0], [60.0, 0.0], [80.0, 0.0]], heading=0.0)


def _conditioned(
    navigation: NavigationConditioning,
    conditioning: PlanningConditioningConfig,
    per_point_dropout: list[float] | None = None,
    *,
    training: bool = True,
    seed: int = 0,
) -> torch.Tensor:
    torch.manual_seed(seed)
    return conditioned_target_points(
        navigation,
        conditioning,
        _DISTANCES_M[: navigation.target_points.shape[1]],
        None if per_point_dropout is None else torch.tensor(per_point_dropout),
        training=training,
    )


def test_lateral_noise_moves_along_the_route_normal_in_training_only() -> None:
    navigation = _navigation([[45.0, 10.0]], heading=torch.pi / 2.0)
    conditioning = PlanningConditioningConfig(
        target_point_lateral_noise_std_m=4.0,
        target_point_dropout_probability=0.0,
    )

    train_target_points = _conditioned(navigation, conditioning)

    # A route heading +y has its left normal along -x, so only x moves.
    torch.testing.assert_close(train_target_points[..., 1], navigation.target_points[..., 1])
    assert 3.7 < float((train_target_points[..., 0] - 45.0).std()) < 4.3
    torch.testing.assert_close(_conditioned(navigation, conditioning, training=False), navigation.target_points)


def test_uniform_lateral_noise_stays_inside_its_bounds_and_spreads_evenly() -> None:
    navigation = _navigation([[45.0, 0.0]], heading=0.0)
    conditioning = PlanningConditioningConfig(
        target_point_lateral_noise_max_m=2.0,
        target_point_dropout_probability=0.0,
    )

    target_points = _conditioned(navigation, conditioning)

    # A route heading +x has its left normal along +y, so only y moves.
    lateral_offsets_m = target_points[..., 1]
    torch.testing.assert_close(target_points[..., 0], navigation.target_points[..., 0])
    assert float(lateral_offsets_m.abs().max()) <= 2.0
    # A uniform draw on [-2, 2] has std 2 / sqrt(3), about 1.15.
    assert 1.1 < float(lateral_offsets_m.std()) < 1.2


@pytest.mark.parametrize("correlated", [False, True])
def test_correlated_lateral_noise_shifts_every_target_point_alike(correlated: bool) -> None:
    navigation = _three_points()
    conditioning = PlanningConditioningConfig(
        target_point_lateral_noise_std_m=1.0,
        target_point_lateral_noise_correlated=correlated,
        target_point_dropout_probability=0.0,
    )

    target_points = _conditioned(navigation, conditioning)

    lateral_offsets_m = target_points[..., 1]
    torch.testing.assert_close(target_points[..., 0], navigation.target_points[..., 0])
    assert 0.9 < float(lateral_offsets_m.std()) < 1.1
    spread_within_sample_m = float((lateral_offsets_m - lateral_offsets_m[:, :1]).abs().max())
    assert (spread_within_sample_m < 1e-6) == correlated


def test_dropout_flips_a_coin_per_sample_and_point_in_training_only() -> None:
    navigation = _three_points()
    conditioning = PlanningConditioningConfig(target_point_dropout_probability=0.5)

    dropped = _conditioned(navigation, conditioning).isnan().all(dim=-1)

    assert 0.47 < float(dropped.float().mean()) < 0.53
    # All three dropped: 0.5 ** 3.
    assert 0.11 < float(dropped.all(dim=1).float().mean()) < 0.14
    assert bool((dropped.any(dim=1) & ~dropped.all(dim=1)).any())
    torch.testing.assert_close(_conditioned(navigation, conditioning, training=False), navigation.target_points)


def test_per_point_dropout_drops_each_at_its_own_rate_in_training_only() -> None:
    navigation = _three_points()
    conditioning = PlanningConditioningConfig(target_point_dropout_probability=0.0)

    dropped_share_per_point = _conditioned(navigation, conditioning, [0.9, 0.5, 0.0]).isnan().all(dim=-1).float()

    share = dropped_share_per_point.mean(dim=0)
    assert 0.88 < float(share[0]) < 0.92
    assert 0.47 < float(share[1]) < 0.53
    assert float(share[2]) == 0.0
    eval_target_points = _conditioned(navigation, conditioning, [0.9, 0.5, 0.0], training=False)
    torch.testing.assert_close(eval_target_points, navigation.target_points)


def test_equal_per_point_dropout_matches_the_single_probability() -> None:
    navigation = _three_points()

    per_point = _conditioned(navigation, PlanningConditioningConfig(target_point_dropout_probability=0.0), [0.5] * 3)
    single = _conditioned(navigation, PlanningConditioningConfig(target_point_dropout_probability=0.5))

    torch.testing.assert_close(per_point, single, equal_nan=True)


def test_full_dropout_drops_every_point_at_inference_too() -> None:
    navigation = _three_points()

    target_points = _conditioned(
        navigation,
        PlanningConditioningConfig(target_point_dropout_probability=1.0),
        training=False,
    )

    assert bool(target_points.isnan().all())


def test_inference_hides_the_points_the_deployment_does_not_serve() -> None:
    navigation = _three_points()
    conditioning = PlanningConditioningConfig(
        target_point_dropout_probability=0.0,
        test_time_target_point_distances_m=[60.0],
    )

    target_points = _conditioned(navigation, conditioning, training=False)

    assert target_points[:, [0, 2]].isnan().all()
    torch.testing.assert_close(target_points[:, 1], navigation.target_points[:, 1])
    torch.testing.assert_close(_conditioned(navigation, conditioning), navigation.target_points)
