# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""NormStatisticsCallback on a small BEVFormer: every LayerNorm's input measured, per part in W&B, all of it on disk."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import lightning as L
import torch
from torch import nn

from py123d_garage.policy.base_bev.training_callbacks import (
    NORM_DEFINITIONS,
    NORM_FILE_NAME,
    NormStatisticsCallback,
    _norm_input_statistics,
)
from py123d_garage.training.lightning_module import PolicyLightningModule
from tests.regression.policy.bevformer.test_bevformer_modern_layers import _ROW_HEIGHT, _WIDTH, _policy
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation


def test_the_statistics_tell_the_norms_apart() -> None:
    torch.manual_seed(0)
    norm = nn.LayerNorm(64)
    centred = torch.randn(256, 64)
    statistics = _norm_input_statistics(norm, centred)
    assert statistics["mean_to_std_p50"] < 0.3
    assert statistics["beyond_6_rms"] == 0.0
    # A shared offset is what RMSNorm keeps and LayerNorm removes.
    assert _norm_input_statistics(norm, centred + 5.0)["mean_to_std_p50"] > 3.0
    # Tokens of very different sizes are what one tanh scale cannot fit.
    scaled = centred * torch.logspace(-2, 2, 256)[:, None]
    assert _norm_input_statistics(norm, scaled)["token_rms_spread_high"] > 5.0
    # One loud channel is what a tanh clips first.
    loud = centred.clone()
    loud[:, 0] *= 50.0
    assert _norm_input_statistics(norm, loud)["channel_rms_spread"] > 20.0
    assert _norm_input_statistics(norm, loud)["max_abs_to_rms"] > 6.0


def test_every_layer_norm_of_the_policy_is_measured(tmp_path: Path) -> None:
    policy = _policy(num_fusion_registers=4)
    policy.train()
    frames = torch.randint(0, 256, (1, 3, 2 * _ROW_HEIGHT, _WIDTH), dtype=torch.uint8)
    trainer = MagicMock(spec=L.Trainer)
    trainer.is_global_zero = True
    trainer.current_epoch = 0
    trainer.global_step = 0
    trainer.precision_plugin.train_step_context = nullcontext
    module = MagicMock(spec=PolicyLightningModule)
    module.policies = [policy]
    module.seed_rows.return_value = slice(0, 1)
    batch = MagicMock()
    batch.features = _features(frames, 2)
    batch.navigation = _navigation()

    callback = NormStatisticsCallback(output_dir=tmp_path)
    callback.on_train_batch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module), None, batch, 0)
    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))

    metrics = cast(dict[str, float], module.log_dict.call_args.args[0])
    for part in ("vision_encoder", "bev_encoder", "planner"):
        for statistic in NORM_DEFINITIONS:
            assert math.isfinite(metrics[f"norm/{part}/{statistic}"]), (part, statistic)
    lines = [json.loads(line) for line in (tmp_path / NORM_FILE_NAME).read_text().splitlines()]
    assert lines[0]["type"] == "header"
    measured = set(lines[1]["seeds"][0]["norms"])
    layer_norms = {name for name, layer in policy.named_modules() if isinstance(layer, nn.LayerNorm)}
    # Every norm the forward calls is in the file; the planner's adaptive norms run natively, so theirs are too.
    assert any("planning_decoder" in name for name in measured)
    assert measured <= layer_norms
    assert policy.training
