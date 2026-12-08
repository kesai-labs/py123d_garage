# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Fourier bands of the condition inputs: fine steps turn the features everywhere, and far inputs never look alike."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import FourierBandsConfig, PlanningConditioningConfig
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.blocks.fourier_features import FourierFeatures
from py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder import PlanningContextEncoder

_DEFAULTS = PlanningConditioningConfig()
# The bands of every condition input with the largest value it must hold and the step it must tell apart.
_INPUTS = [
    (_DEFAULTS.speed_fourier_bands, 64.0, 0.1),
    (_DEFAULTS.velocity_fourier_bands, 64.0, 0.05),
    (_DEFAULTS.acceleration_fourier_bands, 16.0, 0.05),
    (_DEFAULTS.target_point_fourier_bands, 1024.0, 0.25),
    (_DEFAULTS.ego_history_fourier_bands, 256.0, 0.01),
]


def _angle_deg(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    return torch.rad2deg(torch.acos(F.cosine_similarity(first, second, dim=-1).clamp(-1.0, 1.0)))


def test_the_bands_run_from_the_shortest_to_the_longest_wavelength() -> None:
    features = FourierFeatures(0.25, 256.0, bands_per_octave=1)
    assert features.num_bands == 11
    assert features.num_features(2) == 44
    assert features(torch.zeros(3, 2)).shape == (3, 44)
    # Two bands per octave put one band between every two; the range stays.
    denser = FourierFeatures(0.25, 256.0, bands_per_octave=2)
    assert denser.num_bands == 21
    assert denser.limit == features.limit == 64.0
    # A longest wavelength between two bands takes the next one, so the range never shrinks.
    assert FourierFeatures(1.0, 100.0, bands_per_octave=1).num_bands == 8
    with pytest.raises(ValueError, match="below the shortest"):
        FourierFeatures(2.0, 1.0, bands_per_octave=1)


@pytest.mark.parametrize(("bands", "largest", "step"), _INPUTS)
def test_a_step_turns_the_features_alike_at_every_value(bands: FourierBandsConfig, largest: float, step: float) -> None:
    features = FourierFeatures(bands.shortest_wavelength, bands.longest_wavelength, bands.bands_per_octave)
    values = torch.linspace(-largest, largest - step, 2001, dtype=torch.float64)[:, None]
    turn = _angle_deg(features.double()(values), features.double()(values + step))
    assert float(turn.min()) > 5.0
    assert float(turn.max() - turn.min()) < 0.5


@pytest.mark.parametrize(("bands", "largest", "step"), _INPUTS)
def test_values_far_apart_never_share_their_features(bands: FourierBandsConfig, largest: float, step: float) -> None:
    features = FourierFeatures(bands.shortest_wavelength, bands.longest_wavelength, bands.bands_per_octave)
    values = torch.linspace(-largest, largest, 1501)[:, None]
    embedded = F.normalize(features(values), dim=-1)
    far = (values - values.T).abs() >= 16 * step
    closest = torch.rad2deg(torch.acos((embedded @ embedded.T)[far].max().clamp(-1.0, 1.0)))
    assert float(closest) > 30.0


def test_values_beyond_the_range_are_clamped_not_wrapped() -> None:
    features = FourierFeatures(0.25, 256.0, bands_per_octave=2)
    assert features.limit == 64.0
    torch.testing.assert_close(features(torch.tensor([[1000.0]])), features(torch.tensor([[64.0]])))
    # The wrap a missing clamp would give: 64 m/s past the limit looks like standing still in the longest band.
    assert float(_angle_deg(features(torch.tensor([[1000.0]])), features(torch.tensor([[0.0]])))) > 30.0


def _context_encoder(fourier: bool) -> PlanningContextEncoder:
    config = BevformerConfig(
        trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000),
        required_target_point_distances_m=[45.0, 500.0],
        planning_conditioning_config=PlanningConditioningConfig(
            fourier_condition_tokens=fourier,
            use_velocity_vector=True,
            use_acceleration_vector=True,
            ego_history_duration_us=500_000,
        ),
    )
    torch.manual_seed(0)
    return PlanningContextEncoder(input_bev_channels=64, config=config).eval()


@pytest.mark.parametrize("fourier", [False, True])
def test_the_context_has_the_same_tokens_with_and_without_the_bands(fourier: bool) -> None:
    encoder = _context_encoder(fourier)
    # The planning grid's cells, each with its learned position embedding.
    lidar = BevformerConfig().lidar_config
    rows, cols = lidar.lidar_bev_grid_rows, lidar.lidar_bev_grid_cols
    tokens = encoder(
        bev_features=torch.randn(2, 64, rows, cols),
        target_points=torch.tensor([[[45.0, 1.0], [500.0, -20.0]], [[40.0, 0.0], [float("nan"), float("nan")]]]),
        velocity=torch.tensor([0.0, 30.0]),
        velocity_vector=torch.tensor([[0.0, 0.0], [30.0, 0.5]]),
        acceleration_vector=torch.tensor([[0.0, 0.0], [-3.0, 0.2]]),
        ego_history=torch.randn(2, 5, 3),
    )
    # The BEV cells, speed, velocity, acceleration, one token of the 5 past poses, 2 target points.
    assert tokens.shape == (2, rows * cols + 3 + 1 + 2, 256)
    assert bool(tokens.isfinite().all())
    # Every condition input reads the bands, or none does: the ego history too.
    assert (encoder.ego_history_features is not None) == fourier
    assert any(isinstance(module, FourierFeatures) for module in encoder.velocity_encoder) == fourier


def test_the_bands_tell_standing_from_creeping_where_the_raw_speed_barely_does() -> None:
    speeds = torch.tensor([[0.0], [0.5]])
    turn: dict[bool, float] = {}
    for fourier in (False, True):
        # The raw encoder reads the speed divided by max_speed_mps, the bands read meters per second.
        inputs = speeds if fourier else speeds / _DEFAULTS.max_speed_mps
        tokens = _context_encoder(fourier).velocity_encoder(inputs).detach()
        turn[fourier] = float(_angle_deg(tokens[0], tokens[1]))
    assert turn[True] > 5.0 * turn[False]
