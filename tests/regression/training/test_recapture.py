# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""A policy that freezes parts of itself during a training: the step is recorded again and the frozen parts stay put."""

from __future__ import annotations

from dataclasses import replace
from typing import cast
from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from py123d.api import SceneAPI
from torch import Tensor
from torch._dynamo.utils import counters
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.config.schema.training.photometric_augmentation_config import CameraAugmentationConfig
from py123d_garage.config.schema.training.training_config import (
    DataLoaderConfig,
    LightningTrainerConfig,
    MuonConfig,
    OptimizerConfig,
    TrainingConfig,
)
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy
from py123d_garage.training.dataset import TrainingSample
from py123d_garage.training.lightning_module import PolicyLightningModule, StepCaptureCallback
from tests.regression.policy.transfuser.test_transfuser_forward import (  # noqa: F401
    _features,
    _labels,
    _navigation,
    config,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the recorded step runs on the GPU"),
]

_NUM_SEEDS = 2
_SEED_BATCH_SIZE = 2
_BATCHES_PER_EPOCH = 3
_FREEZE_AFTER_EPOCHS = 1
_MAX_EPOCHS = 3


class _Batches(Dataset[TrainingSample]):
    """Loaded batches of random samples, each holding every seed's rows."""

    def __init__(self, policy_config: TransfuserConfig) -> None:
        self._policy_config = policy_config

    def __len__(self) -> int:
        return _BATCHES_PER_EPOCH

    @override
    def __getitem__(self, index: int) -> TrainingSample:
        torch.manual_seed(index)
        num_rows = _NUM_SEEDS * _SEED_BATCH_SIZE
        return TrainingSample(
            scene_apis=[MagicMock(spec=SceneAPI) for _ in range(num_rows)],
            features=_features(self._policy_config, num_rows),
            labels=_labels(self._policy_config, batch_size=num_rows),
            navigation=_navigation(self._policy_config, num_rows),
            source_indices=torch.zeros(num_rows, dtype=torch.long),
            vehicle_types=torch.full((num_rows,), -1),
        )


class _Recorder(StepCaptureCallback):
    """Counts the recordings of the step and keeps every policy's state at the start and after each epoch."""

    def __init__(self) -> None:
        self.captures_at_epoch: list[int] = []
        self.compiled_frames_at_capture: list[int] = []
        self.states_at_start: list[dict[str, Tensor]] = []
        self.states_after_epoch: list[list[dict[str, Tensor]]] = []
        self.frozen_gradients_at_end: list[Tensor] = []

    @staticmethod
    def _states(pl_module: L.LightningModule) -> list[dict[str, Tensor]]:
        module = cast(PolicyLightningModule, pl_module)
        return [
            {name: tensor.detach().clone() for name, tensor in policy.state_dict().items()}
            for policy in module._raw_policies()  # pyright: ignore[reportPrivateUsage]
        ]

    @override
    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.states_at_start = self._states(pl_module)

    @override
    def on_after_step_capture(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.captures_at_epoch.append(trainer.current_epoch)
        self.compiled_frames_at_capture.append(counters["frames"]["ok"])

    @override
    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.states_after_epoch.append(self._states(pl_module))

    @override
    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        # Read here: the trainer moves the policies off the optimizer's buffers when the fit ends.
        module = cast(PolicyLightningModule, pl_module)
        for policy in module._raw_policies():  # pyright: ignore[reportPrivateUsage]
            for parameter in policy.parameters():
                if not parameter.requires_grad:
                    assert parameter.grad is not None
                    self.frozen_gradients_at_end.append(parameter.grad.detach().clone())


def _fit(policy_config: TransfuserConfig, use_muon: bool, compile_mode: str | None) -> _Recorder:
    policy_config = replace(
        policy_config,
        bev_encoder_config=replace(
            policy_config.bev_encoder_config,
            freeze_bev_encoder_after_epochs=_FREEZE_AFTER_EPOCHS,
        ),
        freeze_perception_heads_after_epochs=_FREEZE_AFTER_EPOCHS,
    )
    policies: list[TransfuserPolicy] = []
    for seed in range(_NUM_SEEDS):
        torch.manual_seed(seed)
        policy = TransfuserPolicy(PolicyConfig(transfuser_config=policy_config))
        policy.initialize()
        policies.append(policy)
    module = PolicyLightningModule(
        policies,
        TrainingConfig(
            offline_data_sources=[],
            num_seeds=_NUM_SEEDS,
            dataloader_config=DataLoaderConfig(batch_size=_SEED_BATCH_SIZE),
            lightning_trainer_config=LightningTrainerConfig(max_epochs=_MAX_EPOCHS),
            optimizer_config=OptimizerConfig(muon=MuonConfig(enabled=use_muon), ema_decays=[0.9]),
            camera_augmentation=CameraAugmentationConfig(photometric_augmentation=False),
            compile_mode=compile_mode,
            copy_batch_on_side_stream=False,
            save_model_checkpoint=False,
        ),
    )
    recorder = _Recorder()
    trainer = L.Trainer(
        max_epochs=_MAX_EPOCHS,
        accelerator="gpu",
        devices=1,
        logger=False,
        callbacks=[recorder],
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, DataLoader(_Batches(policy_config), batch_size=None, shuffle=False))
    return recorder


def _moved(before: dict[str, Tensor], after: dict[str, Tensor], prefix: str) -> list[bool]:
    return [not torch.equal(before[name], after[name]) for name in before if name.startswith(prefix)]


@pytest.mark.parametrize("use_muon", [False, True])
def test_frozen_parts_stay_put_while_the_planner_trains_on(config: TransfuserConfig, use_muon: bool) -> None:  # noqa: F811
    """The BEV encoder and the perception heads freeze after the first epoch of three."""
    recorder = _fit(config, use_muon, compile_mode=None)

    assert recorder.captures_at_epoch == [0, _FREEZE_AFTER_EPOCHS]
    for seed in range(_NUM_SEEDS):
        at_freeze, at_end = recorder.states_after_epoch[0][seed], recorder.states_after_epoch[-1][seed]
        frozen_names = [name for name in at_freeze if not name.startswith("planning_decoder.")]
        # Weights and buffers alike: a frozen part is in eval mode, so its batch norm statistics stay too.
        for name in frozen_names:
            assert torch.equal(at_freeze[name], at_end[name]), name
        assert any(_moved(at_freeze, at_end, "planning_decoder."))
        # Before the freeze the encoder trained.
        assert any(_moved(recorder.states_at_start[seed], at_freeze, "bev_encoder."))
    # The clipping norm and the all-reduce read the whole gradient buffer, so a frozen parameter's part holds zeros.
    assert recorder.frozen_gradients_at_end
    assert not any(gradient.any() for gradient in recorder.frozen_gradients_at_end)


@pytest.mark.compiles
def test_a_compiled_policy_compiles_again_for_the_frozen_step(config: TransfuserConfig) -> None:  # noqa: F811
    recorder = _fit(config, use_muon=True, compile_mode="reduce-overhead")

    assert recorder.captures_at_epoch == [0, _FREEZE_AFTER_EPOCHS]
    first_capture_frames, second_capture_frames = recorder.compiled_frames_at_capture
    assert second_capture_frames > first_capture_frames
    at_freeze, at_end = recorder.states_after_epoch[0][0], recorder.states_after_epoch[-1][0]
    for name in at_freeze:
        if not name.startswith("planning_decoder."):
            assert torch.equal(at_freeze[name], at_end[name]), name
    assert any(_moved(at_freeze, at_end, "planning_decoder."))
