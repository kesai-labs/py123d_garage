# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The perspective heads: the output size on any feature stride, the linear head's one token per patch, the depth loss."""

from __future__ import annotations

import math

import pytest
import torch

from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, DepthConfig, SemanticSegmentationConfig
from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.perception_decoder.cnn_perspective_decoder import CnnPerspectiveDecoder
from py123d_garage.policy.base_bev.perception_decoder.linear_perspective_decoder import LinearPerspectiveDecoder

_CHANNELS = 8


def _config(row_height: int = 256, width: int = 352) -> BevformerConfig:
    """Two camera rows of the given size, the current one below a past one."""
    default = BevformerConfig()
    camera = CameraConfig(
        input_cameras=default.camera_config.input_cameras,
        image_width=width,
        image_height=2 * row_height,
        past_camera_offset_us=1_000_000,
        num_past_camera_rows=1,
    )
    return BevformerConfig(camera_config=camera, depth_config=DepthConfig(use_depth=True))


@pytest.mark.parametrize("grid", [(18, 25), (16, 22), (8, 11)])
def test_the_cnn_head_reaches_the_label_size_from_any_feature_grid(grid: tuple[int, int]) -> None:
    """A ViT's stride 14 and 16 and a CNN's stride 32 all land on one camera row's size."""
    decoder = CnnPerspectiveDecoder(_config(), _CHANNELS, 1, "depth")
    depth = decoder(torch.randn(2, _CHANNELS, *grid))
    assert depth.shape == (2, 256, 352)


def test_the_linear_head_resizes_whole_patches_to_the_label_size() -> None:
    """18 x 25 tokens of 14 pixels are 252 x 350, resized to the row's 256 x 352."""
    decoder = LinearPerspectiveDecoder(_config(), _CHANNELS, 1, 14, "depth")
    assert decoder(torch.randn(2, _CHANNELS, 18, 25)).shape == (2, 256, 352)


def test_a_linear_head_token_predicts_its_own_patch_alone() -> None:
    """Changing one token changes the 14 x 14 pixels of its patch and nothing else."""
    decoder = LinearPerspectiveDecoder(_config(row_height=252, width=350), _CHANNELS, 1, 14, "depth")
    grid = torch.randn(1, _CHANNELS, 18, 25)
    changed = grid.clone()
    changed[0, :, 3, 5] += 1.0
    moved = (decoder(grid) - decoder(changed)).abs() > 0
    assert moved[0, 3 * 14 : 4 * 14, 5 * 14 : 6 * 14].all()
    assert int(moved.sum()) == 14 * 14


def test_the_linear_head_gives_every_class_a_map() -> None:
    config = _config()
    config.semantic_segmentation_config = SemanticSegmentationConfig(use_semantic=True)
    classes = config.semantic_segmentation_config.num_semantic_classes
    decoder = LinearPerspectiveDecoder(config, _CHANNELS, classes, 14, "semantic")
    assert decoder(torch.randn(2, _CHANNELS, 18, 25)).shape == (2, classes, 256, 352)


def test_the_depth_loss_is_a_log_error_and_leaves_out_unlabelled_pixels() -> None:
    decoder = CnnPerspectiveDecoder(_config(), _CHANNELS, 1, "depth")
    # The head's output is log(1 + depth): 5 m and 100 m.
    predictions = torch.log1p(torch.tensor([[[5.0, 100.0]]]))
    label = torch.tensor([[[4.0, 0.0]]])
    loss = float(decoder.compute_loss(predictions, label)["loss_depth"])
    assert loss == pytest.approx(math.log(6.0) - math.log(5.0))
    assert float(decoder.compute_metrics(predictions, label)["depth_mae"]) == 1.0


def test_the_depth_output_is_meters_and_trains_from_a_zero_head() -> None:
    """A head that outputs zeros predicts 0 m, and the loss still pulls it toward the label."""
    decoder = LinearPerspectiveDecoder(_config(), _CHANNELS, 1, 14, "depth")
    torch.nn.init.zeros_(decoder.patch_values.weight)
    torch.nn.init.zeros_(decoder.patch_values.bias)
    depth = decoder(torch.randn(1, _CHANNELS, 18, 25))
    assert float(depth.detach().abs().max()) == 0.0
    decoder.compute_loss(depth, torch.full((1, 256, 352), 20.0))["loss_depth"].backward()
    assert decoder.patch_values.bias.grad is not None
    assert float(decoder.patch_values.bias.grad.abs().max()) > 0.0
