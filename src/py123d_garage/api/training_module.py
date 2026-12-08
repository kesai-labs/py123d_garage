# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""What a policy's training callbacks read from the training module and its batches, without importing training."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from torch import nn

from py123d_garage.api.abstract_policy_tensors import AbstractFeatures, AbstractLabels, NavigationConditioning


@runtime_checkable
class SeededTrainingModule(Protocol):
    """The training module: one policy per seed, each training on its share of the loaded batch's rows."""

    @property
    def policies(self) -> nn.ModuleList:
        """Every seed's policy, possibly compiled."""
        ...

    def seed_rows(self, seed_index: int) -> slice:
        """
        The rows of the loaded batch a seed trains on in the current epoch.

        Args:
            seed_index: the seed.

        Returns:
            the seed's rows.
        """
        ...


@runtime_checkable
class TrainingBatch(Protocol):
    """One loaded training batch."""

    @property
    def features(self) -> AbstractFeatures:
        """The policy's input features."""
        ...

    @property
    def labels(self) -> AbstractLabels:
        """The policy's training targets."""
        ...

    @property
    def navigation(self) -> NavigationConditioning:
        """The target points the policy is conditioned on."""
        ...
