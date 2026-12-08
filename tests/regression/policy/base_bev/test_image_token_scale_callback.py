# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The image token RMS logged per level, with and without the norm after BEVFormer's image projections."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import cast
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.base_bev.training_callbacks import ImageTokenScaleCallback
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from py123d_garage.training.lightning_module import PolicyLightningModule
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation


def test_token_rms_is_logged_per_level_and_seed() -> None:
    config = BevformerConfig(
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(image_width=128, image_height=64),
        bev_encoder_config=BevEncoderConfig(vision_encoder_pretrained=False),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    policy.train()
    trainer = MagicMock(spec=L.Trainer)
    trainer.is_global_zero = True
    trainer.precision_plugin.train_step_context = nullcontext
    module = MagicMock(spec=PolicyLightningModule)
    module.policies = [policy]
    callback = ImageTokenScaleCallback()
    callback._batch = (  # pyright: ignore[reportPrivateUsage]
        _features(torch.randint(0, 256, (1, 3, 64, 128), dtype=torch.uint8), 1),
        _navigation(),
    )

    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))

    metrics = cast(dict[str, torch.Tensor], module.log_dict.call_args.args[0])
    num_levels = len(policy.bev_encoder.image_projections)
    assert set(metrics) == {
        name
        for level in range(num_levels)
        for name in (
            f"metric/image_token_rms_level{level}_seed0",
            f"metric/image_token_rms_level{level}",
            f"metric/image_feature_channel_share_level{level}",
            f"metric/image_feature_token_share_level{level}",
            f"metric/image_token_channel_share_level{level}",
            f"metric/image_token_token_share_level{level}",
        )
    }
    assert all(math.isfinite(float(value)) for value in metrics.values())
    for level in range(num_levels):
        assert float(metrics[f"metric/image_token_rms_level{level}"]) == pytest.approx(1.0, abs=0.01)
        # A fresh GroupNorm gives every group the same norm, so one channel holds at most one group's share.
        norms = [m for m in policy.bev_encoder.image_projections[level].modules() if isinstance(m, torch.nn.GroupNorm)]
        groups = norms[-1].num_groups
        assert float(metrics[f"metric/image_token_channel_share_level{level}"]) <= 1.0 / groups + 1e-4
    assert policy.training
