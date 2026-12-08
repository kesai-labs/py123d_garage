# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""Past-frame supervision is refused where no past frame has its own BEV or its own LiDAR count."""

from __future__ import annotations

from dataclasses import replace

import pytest

from py123d_garage.config.schema.policy.base_bev_config import BevSemanticConfig, CameraConfig, CenterNetConfig
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.policy.transfuser.bev_encoder import BevEncoder

_PAST_ROWS = CameraConfig(image_width=128, image_height=128, past_camera_offset_us=500_000, num_past_camera_rows=1)


@pytest.mark.parametrize(
    "heads",
    [
        {"bev_semantic_config": BevSemanticConfig(supervise_past_frames=True, min_lidar_points=1)},
        {"box_detection_config": CenterNetConfig(supervise_past_frames=True, min_lidar_points=1)},
    ],
    ids=["bev_semantic", "center_net"],
)
def test_a_lidar_point_filter_refuses_past_supervision(heads: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="past boxes have no count"):
        BevformerConfig(camera_config=_PAST_ROWS, **heads)  # pyright: ignore[reportArgumentType]


def test_one_transfuser_bev_for_all_frames_refuses_past_bev_supervision() -> None:
    config = TransfuserConfig(camera_config=_PAST_ROWS)
    config = replace(config, bev_semantic_config=replace(config.bev_semantic_config, supervise_past_frames=True))

    with pytest.raises(ValueError, match="needs bev_per_frame"):
        BevEncoder(config, vision_encoder_pretrained=False)
