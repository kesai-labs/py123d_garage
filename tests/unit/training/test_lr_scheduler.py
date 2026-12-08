# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Tests of the learning rates: the shapes, warmups per prefix, peak rates, the checks and the scheduler."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from py123d_garage.config.schema.training.training_config import (
    LrMultiplierConfig,
    LrScheduleConfig,
    LrScheduleShape,
    LrWarmupConfig,
    MuonConfig,
    OptimizerConfig,
    TrainingConfig,
)
from py123d_garage.training.lr_scheduler import LearningRates, LearningRateScheduler

_MAX_EPOCHS = 20
_NO_WARMUPS: dict[str, Any] = {"warmups": []}


def _rates(optimizer_config: OptimizerConfig | None = None, **schedule: Any) -> LearningRates:
    return LearningRates(optimizer_config or OptimizerConfig(), LrScheduleConfig(**schedule), _MAX_EPOCHS)


def test_cosine_cycles_restart_at_their_listed_lengths() -> None:
    """Cycles of 3, 15 and 2 epochs: the factor is 1 where each opens and near 0 just before the next."""
    rates = _rates(cycle_epochs=[3, 15, 2], **_NO_WARMUPS)
    for cycle_start in (0.0, 3.0, 18.0):
        assert rates.factor(cycle_start, ()) == pytest.approx(1.0)
    for cycle_end in (3.0, 18.0, 20.0):
        assert rates.factor(cycle_end - 1e-3, ()) < 1e-6
    assert rates.factor(10.5, ()) == pytest.approx(0.5)
    assert rates.factor(20.0, ()) == 0.0


def test_cosine_without_cycles_is_one_cycle_down_to_the_minimum() -> None:
    rates = _rates(min_factor=0.2, **_NO_WARMUPS)
    assert rates.factor(0.0, ()) == pytest.approx(1.0)
    assert rates.factor(10.0, ()) == pytest.approx(0.6)
    assert rates.factor(20.0, ()) == pytest.approx(0.2)
    factors = [rates.factor(epoch / 10, ()) for epoch in range(200)]
    assert factors == sorted(factors, reverse=True)


def test_no_decay_holds_one_throughout() -> None:
    rates = _rates(decay_epochs=[0.0], **_NO_WARMUPS)
    assert {rates.factor(epoch / 4, ()) for epoch in range(4 * _MAX_EPOCHS)} == {1.0}


def test_a_cycle_holds_until_its_decay_and_then_falls_in_a_half_cosine() -> None:
    """Cycles of 15 and 5 epochs, decaying over their last 3 and 5: 1 until 12, half way at 13.5, near 0 before 15."""
    rates = _rates(cycle_epochs=[15, 5], decay_epochs=[3.0, 5.0], min_factor=0.1, **_NO_WARMUPS)
    assert rates.factor(11.99, ()) == 1.0
    assert rates.factor(12.0, ()) == pytest.approx(1.0)
    assert rates.factor(13.5, ()) == pytest.approx(0.55)
    assert rates.factor(15.0 - 1e-6, ()) == pytest.approx(0.1)
    assert rates.factor(15.0, ()) == pytest.approx(1.0)
    assert rates.factor(17.5, ()) == pytest.approx(0.55)
    assert rates.factor(20.0, ()) == pytest.approx(0.1)


def test_warmup_stable_decay_steps_like_a_constant_run_resumed_into_a_cosine_cooldown() -> None:
    """
    The 551 to 554 recipe in one schedule: 0.75 epochs of warmup, constant to epoch 12, a half cosine to 0 by 15.

    Before epoch 12 the rate is the warmup alone, as in the constant run; from 12 on it is the second cycle of a run
    with cycles [12, 3] that warms up only at its start, as in the resumed one.
    """
    max_epochs, steps_per_epoch = 15, 40
    schedule = LrScheduleConfig.warmup_stable_decay(epochs=15, decay_epochs=3.0, warmup_epochs=0.75)
    one_run = LearningRates(OptimizerConfig(), schedule, max_epochs)
    warmups = one_run.warmups("planning_decoder.weight")
    resumed = LearningRates(
        OptimizerConfig(),
        LrScheduleConfig(cycle_epochs=[12, 3], warmups=[LrWarmupConfig(start_epoch=0.0, epochs=0.75)]),
        max_epochs,
    )
    for step in range(max_epochs * steps_per_epoch):
        epoch = step / steps_per_epoch
        expected = min(1.0, epoch / 0.75) if epoch < 12.0 else resumed.factor(epoch, warmups)
        assert one_run.factor(epoch, warmups) == pytest.approx(expected, abs=1e-12), epoch


def test_drops_multiply_from_their_epochs_on() -> None:
    rates = _rates(shape=LrScheduleShape.drop, drop_epochs=[15.0, 18.0], **_NO_WARMUPS)
    assert rates.factor(14.99, ()) == 1.0
    assert rates.factor(15.0, ()) == pytest.approx(0.1)
    assert rates.factor(17.99, ()) == pytest.approx(0.1)
    assert rates.factor(18.0, ()) == pytest.approx(0.01)


def test_a_warmup_rises_linearly_and_leaves_the_rest_alone() -> None:
    """A warmup at epoch 10 over one epoch: 1 before it, 0 where it starts, half way at 10.5, 1 from 11 on."""
    rates = _rates(decay_epochs=[0.0], **_NO_WARMUPS)
    warmups = [(10.0, 1.0)]
    assert rates.factor(9.99, warmups) == 1.0
    assert rates.factor(10.0, warmups) == 0.0
    assert rates.factor(10.5, warmups) == pytest.approx(0.5)
    assert rates.factor(11.0, warmups) == 1.0


def test_a_warmup_multiplies_the_shape() -> None:
    rates = _rates(cycle_epochs=[20], **_NO_WARMUPS)
    assert rates.factor(10.5, [(10.0, 1.0)]) == pytest.approx(0.5 * rates.factor(10.5, ()))


def test_a_prefixed_warmup_applies_to_its_parameters_on_top_of_the_shared_ones() -> None:
    rates = _rates(
        decay_epochs=[0.0],
        warmups=[
            LrWarmupConfig(start_epoch=0.0, epochs=0.5),
            LrWarmupConfig(start_epoch=10.0, epochs=1.0, prefix="planning_decoder"),
        ],
    )
    assert rates.warmups("bev_encoder.vision_encoder.weight") == ((0.0, 0.5),)
    assert rates.warmups("planning_decoder.layers.0.weight") == ((0.0, 0.5), (10.0, 1.0))
    assert rates.warmups("planning_decoder_twin.weight") == ((0.0, 0.5),)
    assert rates.unmatched_prefixes(["planning_decoder.weight"]) == {}
    assert rates.unmatched_prefixes(["bev_encoder.weight"]) == {"lr_schedule_config.warmups": ["planning_decoder"]}


def test_the_peak_rate_takes_the_longest_prefix_and_muon_its_own_multiplier() -> None:
    rates = _rates(
        OptimizerConfig(
            learning_rate=1.0,
            lr_multipliers=[LrMultiplierConfig("encoder", 0.1), LrMultiplierConfig("encoder.blocks.0", 0.01)],
            muon=MuonConfig(lr_multiplier=3.0),
        ),
    )
    assert rates.peak("planner.weight", use_muon=False) == 1.0
    assert rates.peak("planner.weight", use_muon=True) == 3.0
    assert rates.peak("encoder.blocks.5.weight", use_muon=False) == pytest.approx(0.1)
    assert rates.peak("encoder.blocks.0.weight", use_muon=False) == pytest.approx(0.01)
    assert rates.peak("encoder.blocks.0.weight", use_muon=True) == pytest.approx(0.03)
    assert rates.unmatched_prefixes(["encoder.blocks.5.weight"]) == {"lr_multipliers": ["encoder.blocks.0"]}


@pytest.mark.parametrize(
    ("schedule", "message"),
    [
        ({"cycle_epochs": [5, 10]}, "reach max_epochs"),
        ({"cycle_epochs": [20, 0]}, "must be positive"),
        ({"shape": LrScheduleShape.drop, "drop_epochs": [15.0], "cycle_epochs": [20]}, "belong to the cosine shape"),
        ({"shape": LrScheduleShape.drop, "drop_epochs": [15.0], "decay_epochs": [3.0]}, "belong to the cosine shape"),
        ({"shape": LrScheduleShape.drop, "drop_epochs": [15.0], "min_factor": 0.1}, "belong to the cosine shape"),
        ({"cycle_epochs": [15, 5], "decay_epochs": [3.0]}, "0 to its length"),
        ({"decay_epochs": [21.0]}, "0 to its length"),
        ({"decay_epochs": [-1.0]}, "0 to its length"),
        ({"drop_epochs": [15.0]}, "only it, needs drop_epochs"),
        ({"shape": LrScheduleShape.drop}, "only it, needs drop_epochs"),
        ({"min_factor": 1.5}, r"must be in \[0, 1\]"),
        ({"warmups": [LrWarmupConfig(start_epoch=20.0, epochs=1.0)]}, "must start within"),
        ({"warmups": [LrWarmupConfig(start_epoch=0.0, epochs=0.0)]}, "must start within"),
    ],
)
def test_settings_that_do_not_fit_are_refused(schedule: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _rates(**schedule)


def test_max_epochs_follows_the_cycles_or_stops_them_early() -> None:
    """Unset, the training runs for the cycles' total; a smaller number stops the schedule early; neither is refused."""
    cycles = TrainingConfig(lr_schedule_config=LrScheduleConfig.cosine_cycles([5, 15]))
    assert cycles.effective_max_epochs == 20
    cycles.lightning_trainer_config.max_epochs = 2
    assert cycles.effective_max_epochs == 2
    LearningRates(cycles.optimizer_config, cycles.lr_schedule_config, cycles.effective_max_epochs)
    with pytest.raises(ValueError, match=r"max_epochs or lr_schedule_config\.cycle_epochs"):
        _ = TrainingConfig().effective_max_epochs


def test_warmup_stable_decay_is_one_cycle_with_its_warmup_and_decay() -> None:
    schedule = LrScheduleConfig.warmup_stable_decay(epochs=15, decay_epochs=3.0, warmup_epochs=0.75)
    assert (schedule.shape, schedule.cycle_epochs, schedule.decay_epochs) == (LrScheduleShape.cosine, [15], [3.0])
    assert [(warmup.start_epoch, warmup.epochs, warmup.prefix) for warmup in schedule.warmups] == [(0.0, 0.75, None)]


def test_cosine_cycles_open_every_cycle_with_its_warmup() -> None:
    schedule = LrScheduleConfig.cosine_cycles([5, 15], warmup_fraction=0.1)
    assert schedule.shape == LrScheduleShape.cosine
    assert schedule.cycle_epochs == [5, 15]
    assert [(warmup.start_epoch, warmup.epochs, warmup.prefix) for warmup in schedule.warmups] == [
        (0.0, 0.5, None),
        (5.0, 1.5, None),
    ]


def _optimizer() -> torch.optim.Optimizer:
    return torch.optim.SGD(
        [
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 1.0, "warmups": [[0.0, 1.0]]},
            {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 0.1, "warmups": [[0.0, 1.0], [10.0, 1.0]]},
        ],
        lr=1.0,
    )


def _trace(optimizer: torch.optim.Optimizer, scheduler: LearningRateScheduler, num_steps: int) -> list[list[float]]:
    rates: list[list[float]] = []
    for _ in range(num_steps):
        rates.append([group["lr"] for group in optimizer.param_groups])
        optimizer.step()
        scheduler.step()
    return rates


def test_the_scheduler_sets_every_group_to_its_peak_times_its_factor() -> None:
    """Ten steps an epoch: both groups warm up over the first epoch, the second again from epoch 10."""
    steps_per_epoch = 10
    rates = _rates(decay_epochs=[0.0], **_NO_WARMUPS)
    optimizer = _optimizer()
    trace = _trace(optimizer, LearningRateScheduler(optimizer, rates, steps_per_epoch), _MAX_EPOCHS * steps_per_epoch)
    assert trace[0] == [0.0, 0.0]
    assert trace[5] == pytest.approx([0.5, 0.05])
    assert trace[50] == pytest.approx([1.0, 0.1])
    assert trace[100] == pytest.approx([1.0, 0.0])
    assert trace[105] == pytest.approx([1.0, 0.05])
    assert trace[110] == pytest.approx([1.0, 0.1])


def test_a_resumed_scheduler_continues_from_the_step_count_alone() -> None:
    steps_per_epoch = 10
    rates = _rates(cycle_epochs=[5, 15], **_NO_WARMUPS)
    optimizer = _optimizer()
    scheduler = LearningRateScheduler(optimizer, rates, steps_per_epoch)
    _trace(optimizer, scheduler, 73)
    state = scheduler.state_dict()
    assert state == {"last_epoch": 73}
    expected = _trace(optimizer, scheduler, 20)[1:]

    resumed_optimizer = _optimizer()
    resumed = LearningRateScheduler(resumed_optimizer, rates, steps_per_epoch)
    # A checkpoint of the earlier scheduler class carries more entries.
    resumed.load_state_dict({**state, "T_0": 30, "base_lrs": [5.0, 5.0]})
    assert _trace(resumed_optimizer, resumed, 20)[1:] == expected
