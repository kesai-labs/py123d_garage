# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""BEVFormer with a ViT image encoder on tiles resized to whole patches: one block or several, as they are or merged into a simple feature pyramid, DINOv2, V-JEPA 2.1, Depth Anything V2 and 3, C-RADIO, Theia or DINOv3."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from py123d.geometry import PoseSE2Index

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.presets.training import bevformer as bevformer_training
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from py123d_garage.policy.bevformer.feature_pyramid import SimpleFeaturePyramid
from py123d_garage.training.lr_scheduler import LearningRates
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation

_ROW_HEIGHT = 64
_WIDTH = 128
_DINOV2 = ("vit_small_patch14_reg4_dinov2.lvd142m", [56, 126])
_MOGE_V2 = ("moge_v2_vit_small_patch14", [56, 126])
_DINOV3 = ("vit_small_patch16_dinov3", [64, 128])


@pytest.mark.parametrize(
    ("encoder", "pyramid", "feature_indices", "smoothing"),
    [
        (_DINOV2, False, [11], False),
        (_DINOV2, True, [11], False),
        (_DINOV2, False, [2, 5, 8, 11], False),
        (_DINOV2, True, [2, 5, 8, 11], True),
        (_DINOV2, True, [8, 11], False),
        (_MOGE_V2, True, [11], False),
        (_DINOV3, True, [11], False),
    ],
)
def test_a_vit_drives_and_streams_like_the_canvas(
    encoder: tuple[str, list[int]],
    pyramid: bool,
    feature_indices: list[int],
    smoothing: bool,
) -> None:
    architecture, patch_aligned_size = encoder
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
            vision_encoder_architecture=architecture,
            vision_encoder_pretrained=False,
            vision_encoder_feature_indices=feature_indices,
            vision_encoder_kwargs={"img_size": patch_aligned_size},
            vision_encoder_input_size=patch_aligned_size,
            image_simple_feature_pyramid=pyramid,
            image_projection_smoothing=smoothing,
        ),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    policy.eval()
    # The simple feature pyramid makes four sampled levels of one map; several tapped blocks are merged into it.
    assert len(policy.bev_encoder.image_projections) == (4 if pyramid else len(feature_indices))
    assert (policy.bev_encoder.image_merge is not None) == (pyramid and len(feature_indices) > 1)
    assert any("image_merge" in name for name in policy.state_dict()) == (pyramid and len(feature_indices) > 1)
    frozen_encoder_names = [
        name for name, parameter in policy.bev_encoder.vision_encoder.named_parameters() if not parameter.requires_grad
    ]
    # Depth Anything 3 reads no cameras by default, so its camera encoder freezes.
    assert all(name.startswith("model.camera_encoder.") for name in frozen_encoder_names), frozen_encoder_names

    frames = [torch.randint(0, 256, (1, 3, _ROW_HEIGHT, _WIDTH), dtype=torch.uint8) for _ in range(2)]
    with torch.no_grad():
        canvas = policy.forward(_features(torch.cat(frames, dim=2), 2), _navigation())
        _, current_features = policy.forward_streaming(_features(frames[0], 2), _navigation(), [])
        streamed, _ = policy.forward_streaming(_features(frames[1], 2), _navigation(), [current_features])

    assert canvas.trajectory is not None
    assert streamed.trajectory is not None
    assert torch.isfinite(canvas.trajectory).all()
    torch.testing.assert_close(
        streamed.trajectory[..., : len(PoseSE2Index)],
        canvas.trajectory[..., : len(PoseSE2Index)],
        atol=1e-4,
        rtol=1e-4,
    )


def test_the_pyramid_rounds_its_coarsest_level_up() -> None:
    """An 18 x 25 ViT map: the coarsest level keeps the last column, 9 x 13 instead of 9 x 12."""
    pyramid = SimpleFeaturePyramid(64, ceil_pool=True)

    levels = pyramid(torch.randn(1, 64, 18, 25))

    assert [tuple(level.shape[-2:]) for level in levels] == [(72, 100), (36, 50), (18, 25), (9, 13)]


def test_the_perspective_heads_read_the_merged_map() -> None:
    """With two tapped blocks under the pyramid, the map handed to the perspective heads comes out of the merge layer."""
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
            vision_encoder_feature_indices=[8, 11],
            vision_encoder_kwargs={"img_size": _DINOV2[1]},
            vision_encoder_input_size=_DINOV2[1],
        ),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    torch.manual_seed(0)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=small_bevformer(config)))
    policy.initialize()
    encoder = policy.bev_encoder
    assert encoder.image_merge is not None

    image = torch.rand(1, 3, 2 * _ROW_HEIGHT, _WIDTH) * 255.0
    _, _, image_map = encoder.encode_rows(image, num_rows=2, num_views=1)

    image_map.sum().backward()
    assert encoder.image_merge.weight.grad is not None
    assert encoder.image_merge.weight.grad.abs().sum() > 0


def test_the_resnet34_preset_drives_and_its_optimizer_settings_match_its_parameters() -> None:
    """The preset's encoder settings at test size: four stages as four levels, a finite plan, every prefix matched."""
    training = bevformer_training.resnet34()
    preset = training.policy_config.bevformer_config
    assert preset is not None
    config = replace(
        preset,
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        # The one target point the test's navigation carries.
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(
            image_width=_WIDTH,
            image_height=2 * _ROW_HEIGHT,
            past_camera_offset_us=500_000,
            num_past_camera_rows=1,
        ),
        bev_encoder_config=replace(preset.bev_encoder_config, vision_encoder_pretrained=False),
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    # The preset's fusion layers, which its optimizer settings name.
    config = replace(
        config,
        bev_encoder_config=replace(config.bev_encoder_config, num_layers=preset.bev_encoder_config.num_layers),
    )
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    policy.eval()
    encoder = policy.bev_encoder
    assert encoder.image_pyramid is None
    assert encoder.image_merge is None
    assert len(encoder.image_projections) == 4

    frames = [torch.randint(0, 256, (1, 3, _ROW_HEIGHT, _WIDTH), dtype=torch.uint8) for _ in range(2)]
    with torch.no_grad():
        canvas = policy.forward(_features(torch.cat(frames, dim=2), 2), _navigation())
    assert canvas.trajectory is not None
    assert torch.isfinite(canvas.trajectory).all()

    names = [name for name, _ in policy.named_parameters()]
    optimizer_config = training.optimizer_config
    learning_rates = LearningRates(optimizer_config, training.lr_schedule_config, training.effective_max_epochs)
    assert learning_rates.unmatched_prefixes(names) == {}
    assert all(any(name.startswith(f"{prefix}.") for name in names) for prefix in optimizer_config.muon.exclude)
    assert not any(
        multiplier.prefix.startswith("bev_encoder.vision_encoder") for multiplier in optimizer_config.lr_multipliers
    )
