# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""BEVFormer with several tapped ViT blocks merged into the simple feature pyramid trains through the recorded step."""

from __future__ import annotations

from unittest.mock import MagicMock

import lightning as L
import pytest
import torch
from py123d.api import SceneAPI
from torch.utils.data import DataLoader, Dataset
from typing_extensions import override

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.training.photometric_augmentation_config import CameraAugmentationConfig
from py123d_garage.config.schema.training.training_config import (
    DataLoaderConfig,
    LightningTrainerConfig,
    OptimizerConfig,
    TrainingConfig,
)
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from py123d_garage.training.dataset import TrainingSample
from py123d_garage.training.lightning_module import PolicyLightningModule
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.transfuser.test_transfuser_forward import _features, _labels, _navigation

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="the recorded step runs on the GPU"),
]

_NUM_SEEDS = 2
_SEED_BATCH_SIZE = 2
_BATCHES = 3
_ROW_HEIGHT = 64
_WIDTH = 128


def _config(feature_indices: list[int], drop_path_rate: float = 0.0) -> BevformerConfig:
    config = BevformerConfig(
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(
            image_width=_WIDTH,
            image_height=2 * _ROW_HEIGHT,
            past_camera_offset_us=500_000,
            num_past_camera_rows=1,
        ),
        bev_encoder_config=BevEncoderConfig(
            vision_encoder_pretrained=False,
            vision_encoder_feature_indices=feature_indices,
            vision_encoder_kwargs={"img_size": [56, 126], "drop_path_rate": drop_path_rate},
            vision_encoder_input_size=[56, 126],
            image_simple_feature_pyramid=True,
        ),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    return small_bevformer(config)


class _Batches(Dataset[TrainingSample]):
    """Loaded batches of random samples, each holding every seed's rows."""

    def __init__(self, config: BevformerConfig) -> None:
        self._config = config

    def __len__(self) -> int:
        return _BATCHES

    @override
    def __getitem__(self, index: int) -> TrainingSample:
        torch.manual_seed(index)
        num_rows = _NUM_SEEDS * _SEED_BATCH_SIZE
        return TrainingSample(
            scene_apis=[MagicMock(spec=SceneAPI) for _ in range(num_rows)],
            features=_features(self._config, num_rows),  # pyright: ignore[reportArgumentType]
            labels=_labels(self._config, batch_size=num_rows),  # pyright: ignore[reportArgumentType]
            navigation=_navigation(self._config, num_rows),  # pyright: ignore[reportArgumentType]
            source_indices=torch.zeros(num_rows, dtype=torch.long),
            vehicle_types=torch.full((num_rows,), -1),
        )


@pytest.mark.parametrize("compile_mode", [None, pytest.param("max-autotune", marks=pytest.mark.compiles)])
@pytest.mark.parametrize(
    ("feature_indices", "drop_path_rate", "ema_decays"),
    [([11], 0.0, []), ([2, 5, 8, 11], 0.0, []), ([2, 5, 8, 11], 0.2, []), ([2, 5, 8, 11], 0.0, [0.9, 0.99])],
)
def test_tapped_blocks_train_through_the_recorded_step(
    feature_indices: list[int],
    drop_path_rate: float,
    ema_decays: list[float],
    compile_mode: str | None,
) -> None:
    config = _config(feature_indices, drop_path_rate)
    policies: list[BevformerPolicy] = []
    for seed in range(_NUM_SEEDS):
        torch.manual_seed(seed)
        policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
        policy.initialize()
        policies.append(policy)
    module = PolicyLightningModule(
        policies,
        TrainingConfig(
            offline_data_sources=[],
            num_seeds=_NUM_SEEDS,
            dataloader_config=DataLoaderConfig(batch_size=_SEED_BATCH_SIZE),
            lightning_trainer_config=LightningTrainerConfig(max_epochs=1),
            optimizer_config=OptimizerConfig(ema_decays=ema_decays),
            camera_augmentation=CameraAugmentationConfig(photometric_augmentation=False),
            compile_mode=compile_mode,
            channels_last=True,
            copy_batch_on_side_stream=False,
            save_model_checkpoint=False,
        ),
    )
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="gpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    start = {name: tensor.detach().clone() for name, tensor in policies[0].state_dict().items()}
    trainer.fit(module, DataLoader(_Batches(config), batch_size=None, shuffle=False))
    after = policies[0].state_dict()
    assert any(not torch.equal(start[name], after[name].cpu()) for name in start if name.startswith("bev_encoder."))
