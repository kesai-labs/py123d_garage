# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""OptimizerGroupsCallback: every parameter's optimizer and rate in a table, the rate per module and optimizer logged."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import lightning as L
import torch
from torch import nn

from py123d_garage.training.callbacks import OptimizerGroupsCallback
from py123d_garage.training.lightning_module import PolicyLightningModule


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bev_encoder = nn.ModuleDict({"vision_encoder": nn.Linear(4, 4), "fusion_layers": nn.Linear(4, 4)})
        self.planning_decoder = nn.ModuleDict({"transformer_decoder": nn.Linear(4, 4)})


def test_the_table_and_the_rates_follow_the_groups(tmp_path: Path) -> None:
    policy = _Policy()
    encoder, decoder = policy.bev_encoder, policy.planning_decoder
    # One group spanning two modules, as the optimizer keys groups by rate and decay, not by module.
    optimizer = torch.optim.SGD(
        [
            {"params": [encoder["vision_encoder"].weight, encoder["vision_encoder"].bias], "lr": 3e-5},
            {
                "params": [encoder["fusion_layers"].weight, decoder["transformer_decoder"].weight],
                "lr": 9e-4,
                "use_muon": True,
            },
            {"params": [encoder["fusion_layers"].bias, decoder["transformer_decoder"].bias], "lr": 3e-4},
        ],
        lr=1.0,
    )
    trainer = MagicMock(spec=L.Trainer)
    trainer.is_global_zero = True
    trainer.optimizers = [optimizer]
    module = MagicMock(spec=PolicyLightningModule)
    module.policies = [policy]

    callback = OptimizerGroupsCallback(tmp_path)
    callback.on_train_start(cast(L.Trainer, trainer), cast(L.LightningModule, module))
    callback.on_train_epoch_end(cast(L.Trainer, trainer), cast(L.LightningModule, module))

    table = {row["name"]: row for row in json.loads((tmp_path / "optimizer_groups.json").read_text())}
    assert len(table) == 6
    assert table["planning_decoder.transformer_decoder.weight"]["optimizer"] == "muon"
    assert table["bev_encoder.vision_encoder.weight"]["peak_lr"] == 3e-5
    rates = cast(dict[str, float], module.log_dict.call_args.args[0])
    assert rates == {
        "lr/bev_encoder.vision_encoder/adamw": 3e-5,
        "lr/bev_encoder.fusion_layers/muon": 9e-4,
        "lr/bev_encoder.fusion_layers/adamw": 3e-4,
        "lr/planning_decoder.transformer_decoder/muon": 9e-4,
        "lr/planning_decoder.transformer_decoder/adamw": 3e-4,
    }
