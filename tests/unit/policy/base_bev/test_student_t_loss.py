# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The Student-t trajectory loss of the regression decoder (HT-Policies, arXiv 2610.12231)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from py123d_garage.config.schema.policy.bevformer_config import BevformerConfig
from py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder import (
    RegressionPlanningDecoder,
    student_t_loss,
)

_REGRESSION = "py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder:RegressionPlanningDecoder"


def _config(target: str = _REGRESSION) -> BevformerConfig:
    config = BevformerConfig()
    return replace(
        config,
        planning_config=replace(
            config.planning_config,
            planning_decoder_target=target,
            student_t_trajectory_loss=True,
            unicycle_action_config=None,
            path_config=None,
        ),
    )


def test_a_perfect_prediction_at_scale_one_costs_nothing() -> None:
    label = torch.randn(2, 5, 3)
    assert float(student_t_loss(label, torch.ones(2), label, 4.0)) == pytest.approx(0.0, abs=1e-6)


def test_the_gradient_is_the_gaussian_one_weighted_down_for_large_residuals() -> None:
    label = torch.zeros(1, 4, 3)
    scale = torch.tensor([0.5])
    num_values, dof = 12, 4.0 * 12
    for residual_m in (0.1, 10.0):
        predictions = torch.full((1, 4, 3), residual_m, requires_grad=True)
        student_t_loss(predictions, scale, label, 4.0).backward()
        assert predictions.grad is not None
        squared = num_values * residual_m**2 / scale**2
        weight = (dof + num_values) / (dof + squared)
        expected = residual_m / scale**2 * weight / num_values
        torch.testing.assert_close(predictions.grad, expected.expand(1, 4, 3), rtol=1e-4, atol=1e-7)


@pytest.mark.slow  # builds a full encoder
def test_the_decoder_adds_its_scale_in_training_only() -> None:
    config = _config()
    decoder = RegressionPlanningDecoder(input_bev_channels=512, config=config)
    lidar = config.lidar_config
    bev = torch.randn(2, 512, lidar.lidar_bev_grid_rows, lidar.lidar_bev_grid_cols)
    target_points = torch.randn(2, len(config.required_target_point_distances_m), 2)
    velocity = torch.ones(2)
    decoder.train()
    trained = decoder(bev, target_points, velocity)
    assert trained.shape[-1] == 4
    torch.testing.assert_close(trained[:, :, 3], torch.ones_like(trained[:, :, 3]), atol=2e-3, rtol=0)
    label = torch.randn(2, config.trajectory_num_steps, 3)
    loss = decoder.compute_loss(trained, label)["loss_trajectory"]
    loss.backward()
    assert decoder.scale_head is not None
    assert decoder.scale_head.bias.grad is not None
    decoder.eval()
    assert decoder(bev, target_points, velocity).shape[-1] == 3


def test_the_flow_decoder_refuses_it() -> None:
    with pytest.raises(ValueError, match="regression decoder"):
        _config(
            target="py123d_garage.policy.base_bev.planning_decoder.flow_planning_decoder:FlowPlanningDecoder",
        )
