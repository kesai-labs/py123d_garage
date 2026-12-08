# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Learning-rate multipliers by parameter-name prefix, and the weight drift logged per module."""

from __future__ import annotations

from typing import cast

import pytest
import torch

from py123d_garage.common.row_blocks import row_blocks
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.config.schema.training.training_config import (
    DataLoaderConfig,
    LightningTrainerConfig,
    LrMultiplierConfig,
    LrScheduleConfig,
    LrWarmupConfig,
    MuonConfig,
    OptimizerConfig,
    TrainingConfig,
    WeightDecayConfig,
    WeightDecayTarget,
)
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from py123d_garage.training.lightning_module import PolicyLightningModule
from py123d_garage.training.lr_scheduler import LearningRates, LearningRateScheduler
from py123d_garage.training.muon import Muon
from tests.regression.policy.transfuser.test_transfuser_forward import config  # noqa: F401


def _module(
    config: TransfuserConfig,  # noqa: F811
    lr_schedule_config: LrScheduleConfig | None = None,
) -> tuple[PolicyLightningModule, TransfuserPolicy]:
    torch.manual_seed(0)
    policy = TransfuserPolicy(PolicyConfig(transfuser_config=config))
    policy.initialize()
    module = PolicyLightningModule(
        [policy],
        TrainingConfig(
            offline_data_sources=[],
            num_seeds=1,
            dataloader_config=DataLoaderConfig(batch_size=2),
            compile_mode=None,
            lightning_trainer_config=LightningTrainerConfig(max_epochs=31),
            lr_schedule_config=lr_schedule_config or LrScheduleConfig(),
        ),
    )
    return module, policy


def _learning_rates_by_name(groups: list[dict[str, object]], policy: TransfuserPolicy) -> dict[str, float]:
    names = {id(parameter): name for name, parameter in policy.named_parameters()}
    return {
        names[id(parameter)]: float(group["lr"])  # pyright: ignore[reportArgumentType]
        for group in groups
        for parameter in group["params"]  # pyright: ignore[reportGeneralTypeIssues]
    }


def test_without_multipliers_the_groups_are_the_decayed_and_the_undecayed_one(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    groups = module._param_groups(  # pyright: ignore[reportPrivateUsage]
        policy,
        OptimizerConfig(learning_rate=1e-3, weight_decay=0.01, muon=MuonConfig(enabled=False)),
    )  # pyright: ignore[reportPrivateUsage]
    assert [(group["lr"], group["weight_decay"]) for group in groups] == [(1e-3, 0.01), (1e-3, 0.0)]
    trained = sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad)
    assert sum(parameter.numel() for group in groups for parameter in group["params"]) == trained


def test_the_longest_prefix_sets_the_multiplier(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    encoder_names = [name for name, _ in policy.named_parameters() if name.startswith("bev_encoder.vision_encoder.")]
    first_block = ".".join(encoder_names[0].split(".")[:3])
    multipliers = [LrMultiplierConfig("bev_encoder.vision_encoder", 0.1), LrMultiplierConfig(first_block, 0.01)]
    groups = module._param_groups(policy, OptimizerConfig(learning_rate=1.0, lr_multipliers=multipliers))  # pyright: ignore[reportPrivateUsage]

    assert (groups[0]["lr"], groups[1]["lr"]) == (1.0, 1.0)
    for name, learning_rate in _learning_rates_by_name(groups, policy).items():
        if name.startswith(f"{first_block}."):
            assert learning_rate == pytest.approx(0.01), name
        elif name.startswith("bev_encoder.vision_encoder."):
            assert learning_rate == pytest.approx(0.1), name
        else:
            assert learning_rate == 1.0, name


def test_a_prefix_that_matches_no_parameter_is_refused(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    with pytest.raises(ValueError, match=r"bev_encoder\.image_encode"):
        module._param_groups(
            policy,
            OptimizerConfig(lr_multipliers=[LrMultiplierConfig("bev_encoder.image_encode", 0.1)]),
        )  # pyright: ignore[reportPrivateUsage]


def test_the_schedule_keeps_the_multiplier(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    optimizer_config = OptimizerConfig(
        learning_rate=1e-3,
        lr_multipliers=[LrMultiplierConfig("bev_encoder.vision_encoder", 0.1)],
    )
    groups = module._param_groups(policy, optimizer_config)  # pyright: ignore[reportPrivateUsage]
    optimizer = torch.optim.AdamW(
        [{key: value for key, value in group.items() if key != "start_decay"} for group in groups],
    )
    learning_rates = LearningRates(optimizer_config, module.training_config.lr_schedule_config, max_epochs=31)
    scheduler = LearningRateScheduler(optimizer, learning_rates, steps_per_epoch=4)
    for _ in range(7):
        optimizer.step()
        scheduler.step()
        learning_rates = {round(group["lr"] / optimizer.param_groups[0]["lr"], 6) for group in optimizer.param_groups}
        assert learning_rates == {1.0, 0.1}


def test_weight_drift_is_the_change_in_percent_of_the_start_norm(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    module._start_parameters = [  # pyright: ignore[reportPrivateUsage]
        {name: parameter.detach().clone() for name, parameter in policy.named_parameters()},
    ]
    encoder_parameters = [p for name, p in policy.named_parameters() if name.startswith("bev_encoder.vision_encoder.")]
    with torch.no_grad():
        for parameter in encoder_parameters:
            parameter.mul_(1.5)

    drifts = module._weight_drifts()  # pyright: ignore[reportPrivateUsage]

    assert float(drifts["weight_drift_percent/bev_encoder.vision_encoder"][0]) == pytest.approx(50.0, rel=1e-4)
    assert all(float(values[0]) == 0.0 for name, values in drifts.items() if "vision_encoder" not in name)


def _groups_by_name(groups: list[dict[str, object]], policy: TransfuserPolicy) -> dict[str, dict[str, object]]:
    names = {id(parameter): name for name, parameter in policy.named_parameters()}
    return {
        names[id(parameter)]: group
        for group in groups
        for parameter in group["params"]  # pyright: ignore[reportGeneralTypeIssues]
    }


def test_muon_off_keeps_the_adamw_groups(config: TransfuserConfig) -> None:  # noqa: F811
    """A disabled Muon's exclusions do nothing: the AdamW-only groups, without a use_muon key."""
    module, policy = _module(config)
    plain = module._param_groups(policy, OptimizerConfig(muon=MuonConfig(enabled=False)))  # pyright: ignore[reportPrivateUsage]
    off = module._param_groups(  # pyright: ignore[reportPrivateUsage]
        policy,
        OptimizerConfig(muon=MuonConfig(enabled=False, exclude=["no.such.prefix"])),
    )  # pyright: ignore[reportPrivateUsage]
    assert [{key: value for key, value in group.items() if key != "params"} for group in off] == [
        {key: value for key, value in group.items() if key != "params"} for group in plain
    ]
    assert all("use_muon" not in group for group in off)


def test_muon_takes_the_decayed_matrices_outside_its_exclusions(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    optimizer_config = OptimizerConfig(
        weight_decay=0.01,
        lr_multipliers=[LrMultiplierConfig("bev_encoder.vision_encoder", 0.1)],
        # The default exclusion: the pretrained vision encoder stays on AdamW.
        muon=MuonConfig(enabled=True),
    )
    groups = module._param_groups(policy, optimizer_config)  # pyright: ignore[reportPrivateUsage]
    plain = module._param_groups(  # pyright: ignore[reportPrivateUsage]
        policy,
        OptimizerConfig(weight_decay=0.01, lr_multipliers=[LrMultiplierConfig("bev_encoder.vision_encoder", 0.1)]),
    )
    decayed = {name for name, group in _groups_by_name(plain, policy).items() if group["weight_decay"] == 0.01}
    by_name = _groups_by_name(groups, policy)
    assert set(by_name) == set(_groups_by_name(plain, policy))
    assert groups[0]["use_muon"] is True
    for name, group in by_name.items():
        parameter = policy.get_parameter(name)
        blocks = row_blocks(policy.get_submodule(name.rpartition(".")[0]), parameter)
        on_muon = (
            name in decayed
            and not name.startswith("bev_encoder.vision_encoder.")
            and parameter.shape[0] // blocks >= 32
            and parameter.numel() // parameter.shape[0] >= 32
        )
        assert group["use_muon"] is on_muon, name
        if on_muon:
            assert (group["lr"], group["weight_decay"], group["row_blocks"]) == (
                optimizer_config.learning_rate,
                0.01,
                blocks,
            ), name
    assert any(group["use_muon"] for group in by_name.values())
    assert any(not group["use_muon"] and group["weight_decay"] == 0.01 for group in by_name.values())
    small_heads = [name for name in decayed if policy.get_parameter(name).shape[0] < 32]
    assert small_heads
    assert not any(by_name[name]["use_muon"] for name in small_heads)
    narrow_inputs = [
        name for name in decayed if policy.get_parameter(name).ndim == 2 and policy.get_parameter(name).shape[1] < 32
    ]
    assert narrow_inputs
    assert not any(by_name[name]["use_muon"] for name in narrow_inputs)
    fused = [name for name, group in by_name.items() if group["use_muon"] and cast(int, group["row_blocks"]) > 1]
    assert any(name.endswith("in_proj_weight") for name in fused)


def test_a_muon_exclusion_that_matches_no_parameter_is_refused(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    with pytest.raises(ValueError, match=r"muon\.exclude prefixes match no parameter: \['bev_encoder\.image_encode'\]"):
        module._param_groups(  # pyright: ignore[reportPrivateUsage]
            policy,
            OptimizerConfig(muon=MuonConfig(enabled=True, exclude=["bev_encoder.image_encode"])),
        )


def test_the_muon_groups_build_a_muon_that_steps(config: TransfuserConfig) -> None:  # noqa: F811
    """Two policies' groups straight into Muon on the CPU: every Muon parameter is a matrix, a step moves them."""
    policies = [_module(config)[1], _module(config)[1]]
    module = _module(config)[0]
    optimizer_config = OptimizerConfig(muon=MuonConfig(enabled=True, exclude=["bev_encoder.vision_encoder"]))
    policy_groups = [module._param_groups(policy, optimizer_config) for policy in policies]  # pyright: ignore[reportPrivateUsage]
    optimizer = Muon(policy_groups, lr=1e-3, max_grad_norm=1.0)
    muon_parameters = [p for group in optimizer.param_groups if group["use_muon"] for p in group["params"]]
    assert muon_parameters
    assert all(parameter.ndim >= 2 for parameter in muon_parameters)
    before = [parameter.detach().clone() for parameter in muon_parameters]
    for parameter in (p for group in optimizer.param_groups for p in group["params"]):
        assert parameter.grad is not None
        parameter.grad.copy_(torch.randn_like(parameter))
    optimizer.step()
    assert all(not torch.equal(old, parameter) for old, parameter in zip(before, muon_parameters, strict=True))


def test_a_prefixed_warmup_splits_its_parameters_into_their_own_groups(config: TransfuserConfig) -> None:  # noqa: F811
    shared, own = LrWarmupConfig(0.0, 0.5), LrWarmupConfig(10.0, 1.0, prefix="bev_encoder.vision_encoder")
    module, policy = _module(config, LrScheduleConfig(warmups=[shared, own]))
    groups = module._param_groups(policy, OptimizerConfig(muon=MuonConfig(enabled=False)))  # pyright: ignore[reportPrivateUsage]
    for name, group in _groups_by_name(groups, policy).items():
        expected = [[0.0, 0.5], [10.0, 1.0]] if name.startswith("bev_encoder.vision_encoder.") else [[0.0, 0.5]]
        assert group["warmups"] == expected, name
    module, policy = _module(config, LrScheduleConfig(warmups=[LrWarmupConfig(10.0, 1.0, prefix="no.such.prefix")]))
    with pytest.raises(ValueError, match=r"lr_schedule_config\.warmups prefixes match no parameter"):
        module._param_groups(policy, OptimizerConfig())  # pyright: ignore[reportPrivateUsage]


def test_weight_decays_by_prefix_replace_the_weight_decay(config: TransfuserConfig) -> None:  # noqa: F811
    """Toward zero the matrices take the strength; toward start every parameter is pulled at the unmultiplied rate."""
    module, policy = _module(config)
    encoder_names = [name for name, _ in policy.named_parameters() if name.startswith("bev_encoder.vision_encoder.")]
    first_block = ".".join(encoder_names[0].split(".")[:3])
    optimizer_config = OptimizerConfig(
        learning_rate=1e-3,
        weight_decay=0.01,
        lr_multipliers=[LrMultiplierConfig("bev_encoder.vision_encoder", 0.1)],
        weight_decays=[
            WeightDecayConfig("bev_encoder.vision_encoder", 2.0, WeightDecayTarget.start),
            WeightDecayConfig(first_block, 0.5),
        ],
        muon=MuonConfig(enabled=False),
    )
    groups = module._param_groups(policy, optimizer_config)  # pyright: ignore[reportPrivateUsage]
    plain = module._param_groups(policy, OptimizerConfig(weight_decay=0.01, muon=MuonConfig(enabled=False)))  # pyright: ignore[reportPrivateUsage]
    decayed = {name for name, group in _groups_by_name(plain, policy).items() if group["weight_decay"] == 0.01}
    for name, group in _groups_by_name(groups, policy).items():
        if name.startswith(f"{first_block}."):
            expected = (0.5 if name in decayed else 0.0, 0.0)
        elif name.startswith("bev_encoder.vision_encoder."):
            expected = (0.0, pytest.approx(20.0))
        else:
            expected = (0.01 if name in decayed else 0.0, 0.0)
        assert (group["weight_decay"], group["start_decay"]) == expected, name
    with pytest.raises(ValueError, match=r"weight_decays prefixes match no parameter: \['no\.such\.prefix'\]"):
        module._param_groups(policy, OptimizerConfig(weight_decays=[WeightDecayConfig("no.such.prefix", 0.1)]))  # pyright: ignore[reportPrivateUsage]


def test_the_muon_multiplier_scales_only_the_muon_groups(config: TransfuserConfig) -> None:  # noqa: F811
    module, policy = _module(config)
    groups = module._param_groups(  # pyright: ignore[reportPrivateUsage]
        policy,
        OptimizerConfig(learning_rate=1e-3, muon=MuonConfig(enabled=True, lr_multiplier=4.0)),
    )
    assert {(group["use_muon"], group["lr"]) for group in groups if group["params"]} == {(True, 4e-3), (False, 1e-3)}
