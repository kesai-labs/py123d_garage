# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Every seed's BEV encoder frozen from the first step is in eval mode in the Lightning module, whose fit never calls train()."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import torch

from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.config.schema.training.training_config import DataLoaderConfig, TrainingConfig
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from py123d_garage.training.lightning_module import PolicyLightningModule
from tests.regression.policy.transfuser.test_transfuser_forward import config  # noqa: F401


def test_every_seed_keeps_its_frozen_backbone_in_eval_mode(config: TransfuserConfig) -> None:  # noqa: F811
    frozen = replace(config, bev_encoder_config=replace(config.bev_encoder_config, freeze_bev_encoder_after_epochs=0))
    policies: list[TransfuserPolicy] = []
    for seed in range(2):
        torch.manual_seed(seed)
        policy = TransfuserPolicy(PolicyConfig(transfuser_config=frozen))
        policy.initialize()
        policies.append(policy)

    module = PolicyLightningModule(
        policies,
        TrainingConfig(
            offline_data_sources=[],
            num_seeds=2,
            dataloader_config=DataLoaderConfig(batch_size=2),
            compile_mode=None,
        ),
    )

    for policy in module.policies:
        transfuser = cast(TransfuserPolicy, policy)
        assert not any(submodule.training for submodule in transfuser.bev_encoder.modules())
        assert transfuser.planning_decoder.training
