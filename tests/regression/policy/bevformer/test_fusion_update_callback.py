# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""FusionUpdateCallback on a small BEVFormer: every sublayer's update against its stream, and the stream per layer."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import cast
from unittest.mock import MagicMock

import lightning as L
import torch

from py123d_garage.policy.bevformer.training_callbacks import FusionUpdateCallback
from py123d_garage.training.lightning_module import PolicyLightningModule
from tests.regression.policy.bevformer.test_bevformer_modern_layers import _ROW_HEIGHT, _WIDTH, _policy
from tests.regression.policy.bevformer.test_streaming_bevformer import _features


def test_every_fusion_sublayer_reports_its_update_against_the_stream() -> None:
    policy = _policy(num_fusion_registers=4)
    num_layers = len(policy.bev_encoder.fusion_layers)
    policy.train()
    frames = torch.randint(0, 256, (1, 3, 2 * _ROW_HEIGHT, _WIDTH), dtype=torch.uint8)
    trainer = MagicMock(spec=L.Trainer)
    trainer.is_global_zero = True
    trainer.precision_plugin.train_step_context = nullcontext
    module = MagicMock(spec=PolicyLightningModule)
    module.policies = [policy]
    module.seed_rows.return_value = slice(0, 1)
    batch = MagicMock()
    batch.features = _features(frames, 2)

    callback = FusionUpdateCallback()
    callback.on_train_batch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module), None, batch, 0)
    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))

    metrics = cast(dict[str, float], module.log_dict.call_args.args[0])
    for layer in range(num_layers):
        assert metrics[f"metric/fusion_stream_rms_l{layer}"] > 0.0
        for sublayer in ("spatial_cross_attention", "self_attention", "feed_forward"):
            assert 0.0 < metrics[f"metric/fusion_update_to_stream_l{layer}_{sublayer}"] < math.inf
    assert metrics["metric/fusion_stream_rms_out"] > 0.0
    assert metrics["metric/fusion_update_to_stream_max"] == max(
        value for key, value in metrics.items() if key.startswith("metric/fusion_update_to_stream_l")
    )
    assert policy.training
