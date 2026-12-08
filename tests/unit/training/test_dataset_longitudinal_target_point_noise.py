# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Longitudinal target-point noise: points slide along the route, never past its end, from a session-cached grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest
import torch
from diskcache import FanoutCache
from py123d.api import SceneAPI
from torch import Tensor
from typing_extensions import override

from py123d_garage.api.abstract_policy import AbstractPolicy, CacheTensorSpec
from py123d_garage.api.abstract_policy_config import AbstractPolicyConfig, uniform_offsets_us
from py123d_garage.api.abstract_policy_tensors import (
    AbstractFeatures,
    AbstractLabels,
    AbstractPredictions,
    NavigationConditioning,
)
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.training import dataset as dataset_module
from py123d_garage.training.dataset import (
    TrainingDataset,
    _slid_navigation,  # pyright: ignore[reportPrivateUsage]
    _target_point_route_grid,  # pyright: ignore[reportPrivateUsage]
)

_ROUTE_LENGTH_M = 1000.0


@dataclass(frozen=True)
class _Features(AbstractFeatures):
    velocity: Tensor


@dataclass(frozen=True)
class _Predictions(AbstractPredictions):
    trajectory: Tensor

    @property
    @override
    def ego_trajectory_xy(self) -> Tensor:
        return self.trajectory[..., :2]

    @property
    @override
    def ego_trajectory_se2(self) -> Tensor:
        return self.trajectory


class _Scene:
    def __init__(self, scene_uuid: str, remaining_route_m: float) -> None:
        self.scene_uuid = scene_uuid
        self.log_name = "log"
        self.scene_metadata = SimpleNamespace(dataset="test")
        self.remaining_route_m = remaining_route_m
        self.route_reads = 0


SceneAPI.register(_Scene)


class _Policy(AbstractPolicy[_Features, AbstractLabels, _Predictions]):
    def __init__(self, noise_max_m: float) -> None:
        self._noise_max_m = noise_max_m

    @property
    @override
    def policy_config(self) -> AbstractPolicyConfig:
        return TransfuserConfig(
            trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000),
            required_target_point_distances_m=[80.0],
            target_point_longitudinal_noise_max_m=self._noise_max_m,
        )

    @override
    def build_model(self, from_local_checkpoint: bool) -> None:
        pass

    @override
    def forward(self, features: _Features, navigation: NavigationConditioning) -> _Predictions:
        return _Predictions(trajectory=torch.zeros(1, 1, 3))

    @override
    def build_features(self, scene_api: SceneAPI, cached: dict[str, Tensor]) -> _Features:
        return _Features(velocity=torch.zeros(1))

    @override
    def build_labels(self, scene_api: SceneAPI, cached: dict[str, Tensor]) -> AbstractLabels:
        return AbstractLabels()

    @override
    def _permanent_cache_specs(self) -> dict[str, CacheTensorSpec]:
        return {}

    @override
    def session_cache_names(self) -> frozenset[str]:
        return frozenset({"velocity", "target_points", "target_point_headings"})

    @override
    def build_session_tensors(self, scene_api: SceneAPI, cached: dict[str, Tensor]) -> dict[str, Tensor]:
        return {"velocity": torch.zeros(1)}

    @override
    def compute_loss(self, labels: AbstractLabels, predictions: _Predictions) -> dict[str, Tensor]:
        return {}

    @override
    def loss_weights(self, epoch: int) -> dict[str, float]:
        return {}


def _straight_route_poses(
    scene_api: SceneAPI,
    target_point_distances_m: list[float],
    nan_past_route_end: bool = False,
) -> npt.NDArray[np.float32]:
    """A straight route along x: a point's x is its distance, NaN past the scene's remaining route."""
    scene = cast(_Scene, scene_api)
    scene.route_reads += 1
    distances_m = np.asarray(target_point_distances_m, dtype=np.float32)
    poses = np.stack([distances_m, np.zeros_like(distances_m), np.zeros_like(distances_m)], axis=1)
    poses[distances_m > scene.remaining_route_m] = np.nan
    return poses


@pytest.fixture(autouse=True)
def straight_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dataset_module, "get_target_point_poses", _straight_route_poses)


def _dataset(scenes: list[_Scene], noise_max_m: float, session_cache: FanoutCache | None) -> TrainingDataset:
    return TrainingDataset(
        cast("list[SceneAPI]", scenes),
        _Policy(noise_max_m),
        permanent_cache=None,
        session_cache=session_cache,
        check_scene_coverage=False,
    )


def test_grid_holds_each_point_at_its_distance_plus_every_offset() -> None:
    grid = _target_point_route_grid(cast(SceneAPI, _Scene("a", _ROUTE_LENGTH_M)), [40.0, 80.0], [-1.0, 0.0, 1.0])

    assert grid.shape == (2, 3, 3)
    torch.testing.assert_close(grid[..., 0], torch.tensor([[39.0, 40.0, 41.0], [79.0, 80.0, 81.0]]))


def test_draws_cover_both_sides_on_the_grid() -> None:
    torch.manual_seed(0)
    offsets_m = [step * 0.5 for step in range(-10, 11)]
    grid = _target_point_route_grid(cast(SceneAPI, _Scene("a", _ROUTE_LENGTH_M)), [80.0], offsets_m)

    drawn_m = torch.stack([_slid_navigation(grid).target_points[0, 0] for _ in range(2000)])

    assert set(drawn_m.tolist()) == {80.0 + offset_m for offset_m in offsets_m}
    assert abs(drawn_m.mean().item() - 80.0) < 0.3


def test_draws_stop_at_the_route_end() -> None:
    torch.manual_seed(0)
    offsets_m = [step * 0.5 for step in range(-10, 11)]
    grid = _target_point_route_grid(cast(SceneAPI, _Scene("a", 82.0)), [80.0], offsets_m)

    drawn_m = torch.stack([_slid_navigation(grid).target_points[0, 0] for _ in range(2000)])

    assert drawn_m.min().item() == 75.0
    assert drawn_m.max().item() == 82.0


def test_a_point_past_the_route_end_stays_missing() -> None:
    grid = _target_point_route_grid(cast(SceneAPI, _Scene("a", 78.0)), [80.0], [-5.0, 0.0, 5.0])

    assert _slid_navigation(grid).target_points.isnan().all()


def test_the_grid_is_read_once_per_scene(tmp_path: Path) -> None:
    scenes = [_Scene("a", _ROUTE_LENGTH_M)]
    dataset = _dataset(scenes, 5.0, FanoutCache(str(tmp_path / "session_cache"), shards=2))

    drawn_m = {dataset[0].navigation.target_points[0, 0].item() for _ in range(200)}

    assert scenes[0].route_reads == 1
    assert len(drawn_m) > 10
    assert min(drawn_m) >= 75.0
    assert max(drawn_m) <= 85.0


def test_the_fill_stores_the_grid(tmp_path: Path) -> None:
    scenes = [_Scene("a", _ROUTE_LENGTH_M)]
    dataset = _dataset(scenes, 5.0, FanoutCache(str(tmp_path / "session_cache"), shards=2))

    assert dataset.fill_session_cache(0, 1) == 1
    dataset[0]

    assert scenes[0].route_reads == 1


def test_without_noise_the_points_stay_at_their_distances(monkeypatch: pytest.MonkeyPatch) -> None:
    def from_scene(
        scene_api: SceneAPI,
        target_point_distances_m: list[float],
        nan_past_route_end: bool = False,
    ) -> NavigationConditioning:
        poses = torch.from_numpy(_straight_route_poses(scene_api, target_point_distances_m, nan_past_route_end))
        return NavigationConditioning(target_points=poses[:, :2], target_point_headings=poses[:, 2])

    monkeypatch.setattr(NavigationConditioning, "from_scene", staticmethod(from_scene))
    scenes = [_Scene("a", _ROUTE_LENGTH_M)]
    dataset = _dataset(scenes, 0.0, None)

    assert {dataset[0].navigation.target_points[0, 0].item() for _ in range(20)} == {80.0}
    assert scenes[0].route_reads == 20


def test_correlated_draws_shift_every_point_by_one_offset() -> None:
    torch.manual_seed(0)
    offsets_m = [step * 0.5 for step in range(-20, 21)]
    grid = _target_point_route_grid(cast(SceneAPI, _Scene("a", _ROUTE_LENGTH_M)), [40.0, 60.0, 80.0], offsets_m)

    shifts_m = torch.stack(
        [
            _slid_navigation(grid, correlated=True).target_points[:, 0] - torch.tensor([40.0, 60.0, 80.0])
            for _ in range(500)
        ],
    )

    assert (shifts_m == shifts_m[:, :1]).all()
    assert set(shifts_m[:, 0].tolist()) == set(offsets_m)


def test_correlated_draws_stop_where_the_farthest_point_reaches_the_route_end() -> None:
    torch.manual_seed(0)
    offsets_m = [step * 0.5 for step in range(-20, 21)]
    grid = _target_point_route_grid(cast(SceneAPI, _Scene("a", 83.0)), [40.0, 60.0, 80.0], offsets_m)

    drawn_m = torch.stack([_slid_navigation(grid, correlated=True).target_points[:, 0] for _ in range(500)])

    assert drawn_m[:, 2].max().item() == 83.0
    assert drawn_m[:, 0].max().item() == 43.0


def test_correlated_draws_keep_a_point_past_the_route_end_missing() -> None:
    torch.manual_seed(0)
    offsets_m = [step * 0.5 for step in range(-20, 21)]
    grid = _target_point_route_grid(cast(SceneAPI, _Scene("a", 70.0)), [40.0, 60.0, 80.0], offsets_m)

    drawn_m = torch.stack([_slid_navigation(grid, correlated=True).target_points[:, 0] for _ in range(500)])

    assert drawn_m[:, 2].isnan().all()
    assert (drawn_m[:, 1] - drawn_m[:, 0] == 20.0).all()
    assert drawn_m[:, 1].max().item() == 70.0
