# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import replace
from typing import cast
from unittest.mock import MagicMock

import lightning as L
import torch
from py123d.api import SceneAPI

from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.policy.base_bev.training_callbacks import SpeedGainCallback
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from py123d_garage.training.dataset import TrainingSample
from py123d_garage.training.lightning_module import PolicyLightningModule
from tests.regression.policy.transfuser.test_transfuser_forward import (  # noqa: F401
    _features,
    _labels,
    _navigation,
    config,
)


def test_speed_gain_is_logged_per_seed_and_leaves_the_training_state_alone(config: TransfuserConfig) -> None:  # noqa: F811
    torch.manual_seed(0)
    policy = TransfuserPolicy(PolicyConfig(transfuser_config=config))
    policy.initialize()
    policy.train()
    running_statistics = {name: buffer.clone() for name, buffer in policy.named_buffers() if "running" in name}
    batch_size = 4
    features = replace(_features(config, batch_size=batch_size), velocity=torch.tensor([[0.0], [6.0], [20.0], [25.0]]))
    batch = TrainingSample(
        scene_apis=[cast(SceneAPI, MagicMock(spec=SceneAPI)) for _ in range(batch_size)],
        features=features,
        labels=_labels(config, batch_size=batch_size),
        navigation=_navigation(config, batch_size=batch_size),
        source_indices=torch.zeros(batch_size, dtype=torch.long),
        vehicle_types=torch.full((batch_size,), -1, dtype=torch.long),
    )
    trainer = MagicMock(spec=L.Trainer)
    trainer.is_global_zero = True
    trainer.precision_plugin.train_step_context = nullcontext
    module = MagicMock(spec=PolicyLightningModule)
    module.policies = [policy]
    module.seed_rows.return_value = slice(0, batch_size)

    callback = SpeedGainCallback(config)
    callback.on_train_batch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module), None, batch, 0)
    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))

    module.log_dict.assert_called_once()
    metrics = cast(dict[str, torch.Tensor], module.log_dict.call_args.args[0])
    assert {
        "metric/speed_gain_seed0",
        "metric/speed_gain",
        "metric/speed_gain_consistent_seed0",
        "metric/speed_gain_consistent",
        "metric/along_track_error_fast_seed0",
    } <= set(metrics)
    assert all(math.isfinite(float(value)) for value in metrics.values())
    assert policy.training
    for name, buffer in policy.named_buffers():
        if "running" in name:
            assert torch.equal(buffer, running_statistics[name]), name


def test_speed_gain_skips_a_stage_without_trajectory_labels(config: TransfuserConfig) -> None:  # noqa: F811
    batch_size = 2
    features = replace(_features(config, batch_size=batch_size), velocity=torch.tensor([[6.0], [20.0]]))
    batch = TrainingSample(
        scene_apis=[cast(SceneAPI, MagicMock(spec=SceneAPI)) for _ in range(batch_size)],
        features=features,
        labels=replace(_labels(config, batch_size=batch_size), trajectory=None),
        navigation=_navigation(config, batch_size=batch_size),
        source_indices=torch.zeros(batch_size, dtype=torch.long),
        vehicle_types=torch.full((batch_size,), -1, dtype=torch.long),
    )
    trainer = MagicMock(spec=L.Trainer)
    trainer.is_global_zero = True
    module = MagicMock(spec=PolicyLightningModule)
    module.policies = []

    callback = SpeedGainCallback(config)
    callback.on_train_batch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module), None, batch, 0)
    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))

    module.log_dict.assert_not_called()
