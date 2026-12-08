# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Every parameter's learning rate at every step: its peak rate times the schedule's shape times its warmups."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from torch.optim.lr_scheduler import LRScheduler
from typing_extensions import override

from py123d_garage.config.schema.training.training_config import LrScheduleConfig, LrScheduleShape, OptimizerConfig


def matching_prefixes(prefixes: Iterable[str], name: str) -> list[str]:
    """
    The prefixes a parameter name falls under.

    Args:
        prefixes: parameter-name prefixes.
        name: a parameter's name.

    Returns:
        the prefixes equal to the name or to one of its leading dotted parts.
    """
    return [prefix for prefix in prefixes if name == prefix or name.startswith(f"{prefix}.")]


class LearningRates:
    """
    The one place that decides a learning rate: a parameter's rate at an epoch is peak(name) times
    factor(epoch, warmups(name)).
    """

    def __init__(self, optimizer_config: OptimizerConfig, schedule_config: LrScheduleConfig, max_epochs: int) -> None:
        """
        Check the settings and keep them.

        Args:
            optimizer_config: the peak learning rate and its multipliers.
            schedule_config: the shape and the warmups.
            max_epochs: Epochs the training runs for; fewer than the cycles' total stops the schedule early.

        Raises:
            ValueError: If a setting is out of range, belongs to another shape, or the cycles end before max_epochs.
        """
        shape = schedule_config.shape
        cycle_epochs = [max_epochs] if schedule_config.cycle_epochs is None else list(schedule_config.cycle_epochs)
        decay_epochs = None if schedule_config.decay_epochs is None else list(schedule_config.decay_epochs)
        drop_epochs = list(schedule_config.drop_epochs)
        if shape != LrScheduleShape.cosine and (
            schedule_config.cycle_epochs is not None or decay_epochs is not None or schedule_config.min_factor != 0.0
        ):
            raise ValueError(f"cycle_epochs, decay_epochs and min_factor belong to the cosine shape, not {shape.value}")
        if decay_epochs is not None and (
            len(decay_epochs) != len(cycle_epochs)
            or not all(0.0 <= decay <= length for decay, length in zip(decay_epochs, cycle_epochs, strict=True))
        ):
            raise ValueError(f"decay_epochs {decay_epochs} must give each of the cycles {cycle_epochs} 0 to its length")
        if (shape == LrScheduleShape.drop) != bool(drop_epochs):
            raise ValueError(f"the drop shape, and only it, needs drop_epochs; got {shape.value} with {drop_epochs}")
        if min(cycle_epochs) < 1 or sum(cycle_epochs) < max_epochs:
            raise ValueError(f"cycle_epochs {cycle_epochs} must be positive and reach max_epochs {max_epochs}")
        if not (0.0 <= schedule_config.min_factor <= 1.0 and 0.0 <= schedule_config.drop_factor <= 1.0):
            raise ValueError(
                f"min_factor {schedule_config.min_factor} and drop_factor {schedule_config.drop_factor} must be in "
                "[0, 1]",
            )
        for warmup in schedule_config.warmups:
            if not (0.0 <= warmup.start_epoch < sum(cycle_epochs) and warmup.epochs > 0.0):
                raise ValueError(f"a warmup must start within the schedule and take time, got {warmup}")
        self._learning_rate = optimizer_config.learning_rate
        self._multipliers = {entry.prefix: entry.multiplier for entry in optimizer_config.lr_multipliers}
        self._muon_multiplier = optimizer_config.muon.lr_multiplier
        self._shape = shape
        self._cycle_epochs = cycle_epochs
        self._decay_epochs = decay_epochs
        self._min_factor = schedule_config.min_factor
        self._drop_epochs = drop_epochs
        self._drop_factor = schedule_config.drop_factor
        self._warmups = list(schedule_config.warmups)

    def unmatched_prefixes(self, names: Iterable[str]) -> dict[str, list[str]]:
        """
        Find the prefixes of the multipliers and warmups that match none of the parameters.

        Args:
            names: the names of the trained parameters.

        Returns:
            per setting with such prefixes, the prefixes, sorted.
        """
        names = list(names)
        prefixes_by_setting = {
            "lr_multipliers": set(self._multipliers),
            "lr_schedule_config.warmups": {warmup.prefix for warmup in self._warmups if warmup.prefix is not None},
        }
        unmatched = {
            setting: sorted(prefixes - {prefix for name in names for prefix in matching_prefixes(prefixes, name)})
            for setting, prefixes in prefixes_by_setting.items()
        }
        return {setting: prefixes for setting, prefixes in unmatched.items() if prefixes}

    def peak(self, name: str, use_muon: bool) -> float:
        """
        A parameter's learning rate where the shape and the warmups are at 1.

        Args:
            name: the parameter's name.
            use_muon: whether Muon trains it.

        Returns:
            learning_rate times the multiplier of the longest lr_multipliers prefix, or 1, and for Muon times
            muon.lr_multiplier.
        """
        prefixes = matching_prefixes(self._multipliers, name)
        multiplier = self._multipliers[max(prefixes, key=len)] if prefixes else 1.0
        return self._learning_rate * multiplier * (self._muon_multiplier if use_muon else 1.0)

    def warmups(self, name: str) -> tuple[tuple[float, float], ...]:
        """
        The warmups that apply to a parameter.

        Args:
            name: the parameter's name.

        Returns:
            per warmup without a prefix or with one the name falls under, its start epoch and its length in epochs.
        """
        return tuple(
            (warmup.start_epoch, warmup.epochs)
            for warmup in self._warmups
            if warmup.prefix is None or matching_prefixes([warmup.prefix], name)
        )

    def factor(self, epoch: float, warmups: Sequence[Sequence[float]]) -> float:
        """
        The factor on a peak learning rate at one point of the training.

        Args:
            epoch: the point, in epochs from the training's start.
            warmups: the parameter's warmups, as warmups returns them.

        Returns:
            the shape's factor times every warmup's: 0 where a warmup starts, rising linearly to 1 at its end. A cosine
            cycle with decay_epochs holds at 1 until its last decay_epochs; without, its decay starts where the warmup
            that starts with the cycle ends, so the warmup rises to the peak.
        """
        factor = self._shape_factor(epoch, warmups)
        for start_epoch, epochs in warmups:
            if start_epoch <= epoch < start_epoch + epochs:
                factor *= (epoch - start_epoch) / epochs
        return factor

    def _shape_factor(self, epoch: float, warmups: Sequence[Sequence[float]]) -> float:
        if self._shape == LrScheduleShape.drop:
            return float(self._drop_factor ** sum(drop_epoch <= epoch for drop_epoch in self._drop_epochs))
        cycle_start = 0.0
        for index, length in enumerate(self._cycle_epochs):
            if epoch < cycle_start + length:
                cycle_end = cycle_start + length
                if self._decay_epochs is not None:
                    decay_start = cycle_end - self._decay_epochs[index]
                    if epoch < decay_start:
                        return 1.0
                else:
                    decay_start = max(
                        (start + epochs for start, epochs in warmups if start == cycle_start),
                        default=cycle_start,
                    )
                    # A warmup as long as its cycle leaves no time to decay: the cosine then spans the whole cycle.
                    if decay_start >= cycle_end:
                        decay_start = cycle_start
                progress = max(0.0, epoch - decay_start) / (cycle_end - decay_start)
                return self._min_factor + (1.0 - self._min_factor) * (1.0 + math.cos(math.pi * progress)) / 2.0
            cycle_start += length
        return self._min_factor


class LearningRateScheduler(LRScheduler):
    """
    Sets every param group's learning rate to its rate at construction times LearningRates.factor.

    A group's warmups are its "warmups" entry at construction; a group without the entry has none. The saved state is
    the step count alone, so a resumed training takes its rates from the config and the step, never from a checkpoint.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        learning_rates: LearningRates,
        steps_per_epoch: int,
    ) -> None:
        """
        Build the schedule.

        Args:
            optimizer: Optimizer whose learning rates are set; each group's rate is its peak.
            learning_rates: the schedule's factor.
            steps_per_epoch: Optimizer steps in one epoch.
        """
        self._learning_rates = learning_rates
        self._steps_per_epoch = steps_per_epoch
        self._group_warmups: list[Sequence[Sequence[float]]] = [
            group.get("warmups", ()) for group in optimizer.param_groups
        ]
        super().__init__(optimizer)

    # Torch's stubs disagree on get_lr's return type across supported versions.
    @override
    def get_lr(self) -> list[float]:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Compute each parameter group's learning rate at the current step."""
        epoch = max(0, self.last_epoch) / self._steps_per_epoch
        return [
            float(base * self._learning_rates.factor(epoch, warmups))
            for base, warmups in zip(self.base_lrs, self._group_warmups, strict=True)
        ]

    @override
    def state_dict(self) -> dict[str, Any]:
        """Save the step count."""
        return {"last_epoch": self.last_epoch}

    @override
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the step count; a checkpoint's other entries are ignored."""
        self.last_epoch = state_dict["last_epoch"]
