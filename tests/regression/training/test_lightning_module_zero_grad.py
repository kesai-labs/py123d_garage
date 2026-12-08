# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The module's zero_grad, which Lightning's Trainer calls before the first step, keeps NAdamW's gradient views."""

from __future__ import annotations

import torch

from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.config.schema.training.training_config import (
    DataLoaderConfig,
    LightningTrainerConfig,
    OptimizerConfig,
    TrainingConfig,
)
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from py123d_garage.training.lightning_module import PolicyLightningModule
from py123d_garage.training.nadamw import NAdamW
from tests.regression.policy.transfuser.test_transfuser_forward import config  # noqa: F401


def test_zero_grad_keeps_every_gradient_a_view_into_the_flat_buffer(config: TransfuserConfig) -> None:  # noqa: F811
    policies: list[TransfuserPolicy] = []
    for seed in range(2):
        torch.manual_seed(seed)
        policy = TransfuserPolicy(PolicyConfig(transfuser_config=config))
        policy.initialize()
        policies.append(policy)
    module = PolicyLightningModule(
        policies,
        TrainingConfig(
            offline_data_sources=[],
            num_seeds=2,
            dataloader_config=DataLoaderConfig(batch_size=2),
            lightning_trainer_config=LightningTrainerConfig(max_epochs=31),
            compile_mode=None,
        ),
    )
    module._nadamw = NAdamW(  # pyright: ignore[reportPrivateUsage]
        [module._param_groups(policy, OptimizerConfig(weight_decay=0.01)) for policy in policies],  # pyright: ignore[reportPrivateUsage]
        lr=1e-3,
    )
    for policy in policies:
        for parameter in policy.parameters():
            if parameter.grad is not None:
                parameter.grad.fill_(1.0)

    module.zero_grad()

    for policy, flat_grads in zip(policies, module._nadamw.flat_gradients, strict=True):  # pyright: ignore[reportPrivateUsage]
        for name, parameter in policy.named_parameters():
            if not parameter.requires_grad:
                continue
            assert parameter.grad is not None, name
            assert parameter.grad.untyped_storage().data_ptr() == flat_grads.untyped_storage().data_ptr(), name
            assert not parameter.grad.any(), name
