# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The fast kedec position reader against py123d's decoder, in both modes and frames."""

from __future__ import annotations

import numpy as np
import pytest
from py123d.common.io.lidar.kedec_lidar_io import (
    encode_point_cloud_as_kedec_binary,
    load_point_cloud_from_kedec_binary,
)
from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig

from py123d_garage.py123d_help.scene_readers.sweep_positions import kedec_positions


def _spinning_sweep(num_beams: int = 16, num_columns: int = 180) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """A sweep of a spinning LiDAR 1.8 m up: every beam and column once, at noisy ranges, with its grid indices."""
    generator = np.random.default_rng(0)
    beam, column = np.meshgrid(np.arange(num_beams), np.arange(num_columns), indexing="ij")
    elevation = np.deg2rad(-15.0 + 30.0 * beam / (num_beams - 1)) + generator.normal(0.0, 1e-4, beam.shape)
    azimuth = 2.0 * np.pi * column / num_columns + generator.normal(0.0, 1e-4, beam.shape)
    distance = generator.uniform(0.5, 120.0, beam.shape)
    points = np.stack(
        [
            distance * np.cos(elevation) * np.cos(azimuth) + 1.0,
            distance * np.cos(elevation) * np.sin(azimuth),
            distance * np.sin(elevation) + 1.8,
        ],
        axis=-1,
    ).reshape(-1, 3)
    features = {
        "intensity": generator.integers(0, 255, beam.size).astype(np.uint8),
        "channel": beam.reshape(-1).astype(np.uint8),
        "column": column.reshape(-1).astype(np.uint16),
    }
    return points.astype(np.float32), features


@pytest.mark.parametrize("mode", ["grid", "spherical"])
@pytest.mark.parametrize("frame", ["position", "pose"])
def test_the_positions_are_those_of_py123ds_decoder(mode: str, frame: str) -> None:
    points, features = _spinning_sweep()
    blob = encode_point_cloud_as_kedec_binary(
        points,
        features,
        PointCloudCodecConfig(kedec_mode=mode, kedec_frame=frame),
    )

    positions = kedec_positions(blob)

    reference, _ = load_point_cloud_from_kedec_binary(blob)
    assert positions.dtype == np.float32
    np.testing.assert_allclose(positions, reference, rtol=0, atol=2e-6)


def test_a_corrupt_blob_is_refused() -> None:
    points, features = _spinning_sweep()
    blob = encode_point_cloud_as_kedec_binary(points, features, PointCloudCodecConfig())
    with pytest.raises(ValueError, match="kedec"):
        kedec_positions(blob[:-1] + bytes([blob[-1] ^ 1]))
