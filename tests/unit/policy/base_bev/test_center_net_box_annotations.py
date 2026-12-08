# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""CenterNet loss: a sample of a source without box annotations adds no loss and no gradient; both yaw forms."""

from __future__ import annotations

import dataclasses
import math

import pytest
import torch

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CenterNetConfig
from py123d_garage.config.schema.policy.transfuser_config import TransfuserConfig
from py123d_garage.policy.base_bev.perception_decoder.bev_centernet_decoder import CenterNetDecoder, CenterNetLabels

_HEIGHT, _WIDTH = 8, 8


def _config(yaw_sine_cosine: bool = False) -> TransfuserConfig:
    return TransfuserConfig(
        trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        box_detection_config=CenterNetConfig(yaw_sine_cosine=yaw_sine_cosine),
    )


def _labels(config: TransfuserConfig, annotated: list[bool]) -> CenterNetLabels:
    """One box per sample, at its own pixel, so every sample has a loss of its own."""
    batch_size = len(annotated)
    heatmap = torch.zeros(batch_size, config.box_detection_config.num_box_classes, _HEIGHT, _WIDTH)
    pixel_weight = torch.zeros(batch_size, 2, _HEIGHT, _WIDTH)
    for sample in range(batch_size):
        heatmap[sample, 0, sample, sample] = 1.0
        pixel_weight[sample, :, sample, sample] = 1.0
    return CenterNetLabels(
        center_net_heatmap=heatmap,
        center_net_wh=torch.ones(batch_size, 2, _HEIGHT, _WIDTH),
        center_net_offset=torch.full((batch_size, 2, _HEIGHT, _WIDTH), 0.5),
        center_net_yaw=torch.full((batch_size, 2, _HEIGHT, _WIDTH), 0.1),
        center_net_pixel_weight=pixel_weight,
        center_net_avg_factor=torch.ones(batch_size),
        center_net_has_box_annotations=torch.tensor(annotated),
    )


def test_unannotated_sample_adds_no_loss_and_no_gradient() -> None:
    config = _config()
    torch.manual_seed(0)
    decoder = CenterNetDecoder(config)
    grid = torch.randn(2, config.box_detection_config.box_head_input_channels, _HEIGHT, _WIDTH, requires_grad=True)

    losses = decoder.compute_loss(decoder(grid), _labels(config, [True, False]))
    alone = decoder.compute_loss(decoder(grid[:1]), _labels(config, [True]))
    torch.stack(list(losses.values())).sum().backward()  # pyright: ignore[reportUnknownMemberType]

    for name, loss in losses.items():
        assert loss.item() == pytest.approx(alone[name].item(), rel=1e-5), name
    assert grid.grad is not None
    assert torch.equal(grid.grad[1], torch.zeros_like(grid.grad[1]))


def test_fully_annotated_batch_keeps_the_plain_mean() -> None:
    config = _config()
    torch.manual_seed(0)
    decoder = CenterNetDecoder(config)
    grid = torch.randn(2, config.box_detection_config.box_head_input_channels, _HEIGHT, _WIDTH)

    both = decoder.compute_loss(decoder(grid), _labels(config, [True, True]))
    first = decoder.compute_loss(decoder(grid[:1]), _labels(config, [True]))
    second_labels = _labels(config, [True, True])
    second = decoder.compute_loss(
        decoder(grid[1:]),
        CenterNetLabels(**{name: tensor[1:] for name, tensor in second_labels.named_tensors()}),
    )

    for name, loss in both.items():
        assert loss.item() == pytest.approx((first[name].item() + second[name].item()) / 2, rel=1e-5), name


@pytest.mark.parametrize(
    ("yaw_sine_cosine", "yaw_losses"),
    [(False, {"loss_center_net_yaw_class", "loss_center_net_yaw_res"}), (True, {"loss_center_net_yaw"})],
)
def test_each_yaw_form_has_its_losses_and_decodes_its_own_target(yaw_sine_cosine: bool, yaw_losses: set[str]) -> None:
    config = _config(yaw_sine_cosine)
    torch.manual_seed(0)
    decoder = CenterNetDecoder(config)
    grid = torch.randn(1, config.box_detection_config.box_head_input_channels, _HEIGHT, _WIDTH)
    yaw_rad = 2.5
    labels = _labels(config, [True])
    labels.center_net_yaw[:, 0] = math.sin(yaw_rad)
    labels.center_net_yaw[:, 1] = math.cos(yaw_rad)

    predictions = decoder(grid)
    losses = decoder.compute_loss(predictions, labels)
    assert {name for name in losses if "yaw" in name} == yaw_losses

    if yaw_sine_cosine:
        predictions = dataclasses.replace(predictions, yaw_pred=labels.center_net_yaw)
    else:
        # 2.5 rad lies in bin 5 of 12 (centers 30 degrees apart), 2.5 - 5 * pi / 6 past its center.
        yaw_class_pred = torch.zeros(1, config.box_detection_config.num_yaw_bins, _HEIGHT, _WIDTH)
        yaw_class_pred[:, 5] = 1.0
        predictions = dataclasses.replace(
            predictions,
            yaw_class_pred=yaw_class_pred,
            yaw_res_pred=torch.full((1, 1, _HEIGHT, _WIDTH), yaw_rad - 5 * math.pi / 6),
        )
        exact = decoder.compute_loss(predictions, labels)
        assert exact["loss_center_net_yaw_res"].item() == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(predictions.yaw_rad, torch.full((1, _HEIGHT, _WIDTH), yaw_rad), atol=1e-5)
