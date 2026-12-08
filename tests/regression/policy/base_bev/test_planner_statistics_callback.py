# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""PlannerStatisticsCallback on a small policy: every statistic finite, the starts kept and re-taken at the restart."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import replace
from typing import cast
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from py123d.api import SceneAPI

from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.policy.base_bev.training_callbacks import PlannerStatisticsCallback
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from py123d_garage.training.dataset import TrainingSample
from py123d_garage.training.lightning_module import PolicyLightningModule
from tests.regression.policy.transfuser.test_transfuser_forward import (  # noqa: F401
    _features,
    _labels,
    _navigation,
    config,
)


def test_the_planner_statistics_are_logged_and_the_starts_follow_the_restart(config: TransfuserConfig) -> None:  # noqa: F811
    torch.manual_seed(0)
    policy = TransfuserPolicy(PolicyConfig(transfuser_config=config))
    policy.initialize()
    policy.train()
    batch_size = 2
    batch = TrainingSample(
        scene_apis=[cast(SceneAPI, MagicMock(spec=SceneAPI)) for _ in range(batch_size)],
        features=replace(_features(config, batch_size=batch_size), velocity=torch.tensor([[3.0], [12.0]])),
        labels=_labels(config, batch_size=batch_size),
        navigation=_navigation(config, batch_size=batch_size),
        source_indices=torch.zeros(batch_size, dtype=torch.long),
        vehicle_types=torch.full((batch_size,), -1, dtype=torch.long),
    )
    trainer = MagicMock(spec=L.Trainer)
    trainer.is_global_zero = True
    trainer.current_epoch = 0
    trainer.precision_plugin.train_step_context = nullcontext
    module = MagicMock(spec=PolicyLightningModule)
    module.policies = [policy]
    module.seed_rows.return_value = slice(0, batch_size)

    callback = PlannerStatisticsCallback(restart_epoch=1)
    callback.on_train_start(cast(L.Trainer, trainer), cast(L.LightningModule, module))
    callback.on_train_batch_start(cast(L.Trainer, trainer), cast(L.LightningModule, module), batch, 0)
    callback.on_train_batch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module), None, batch, 0)
    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))

    metrics = cast(dict[str, float], module.log_dict.call_args.args[0])
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["embedding/planner.bev_position_embedding/cosine_to_start"] == pytest.approx(1.0, abs=1e-5)
    assert "embedding/planner.status_position_embedding/rms" in metrics
    assert metrics["planner/bev_position_to_content"] > 0.0
    assert 0.0 < metrics["planner/speed_token_speed_share_10mps"] <= 1.0
    # The modulation starts at zero, so every gate and scale is 1 and every shift 0, and every sublayer adds an update.
    num_layers = config.planning_config.num_bev_cross_attention_layers
    for layer in range(num_layers):
        for sublayer in ("self_attention", "cross_attention", "feed_forward"):
            prefix = f"planner/layer{layer}_{sublayer}"
            assert metrics[f"{prefix}/gate_mean"] == pytest.approx(1.0)
            assert metrics[f"{prefix}/gate_p99"] == pytest.approx(1.0)
            assert metrics[f"{prefix}/scale_mean"] == pytest.approx(1.0)
            assert metrics[f"{prefix}/shift_rms"] == pytest.approx(0.0)
            assert metrics[f"{prefix}/update_to_stream"] > 0.0
    assert metrics["planner/gate_p99_max"] == pytest.approx(1.0)
    assert metrics["planner/update_to_stream_max"] > 0.0
    assert policy.training

    # The restart redraws the planner; the next start is taken at the restart epoch's first batch.
    with torch.no_grad():
        policy.planning_decoder.planning_context_encoder.status_pos_embedding.add_(1.0)
    trainer.current_epoch = 1
    callback.on_train_batch_start(cast(L.Trainer, trainer), cast(L.LightningModule, module), batch, 0)
    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))
    metrics = cast(dict[str, float], module.log_dict.call_args.args[0])
    assert metrics["embedding/planner.status_position_embedding/cosine_to_start"] == pytest.approx(1.0, abs=1e-5)
