# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI
"""The planning restart: no planning gradient reaches the BEV encoder before restart_epoch, the decoder restarts at it."""

from __future__ import annotations

import pytest
import torch
from py123d.geometry import PoseSE2Index

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig, PlanningConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.policy.bevformer.bevformer_policy import BevformerPolicy
from tests.regression.policy.bevformer.small_config import small_bevformer
from tests.regression.policy.bevformer.test_streaming_bevformer import _features, _navigation

_RESTART_EPOCH = 2
_ROW_HEIGHT = 64
_WIDTH = 128
_REGRESSION_DECODER = (
    "py123d_garage.policy.base_bev.planning_decoder.regression_planning_decoder:RegressionPlanningDecoder"
)


def _policy(restart_epoch: int | None, num_fusion_registers: int = 0) -> BevformerPolicy:
    # No pretrained download: CI runs offline.
    config = BevformerConfig(
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(
            image_width=_WIDTH,
            image_height=2 * _ROW_HEIGHT,
            past_camera_offset_us=500_000,
            num_past_camera_rows=1,
        ),
        bev_encoder_config=BevEncoderConfig(vision_encoder_pretrained=False, num_fusion_registers=num_fusion_registers),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
        planning_config=PlanningConfig(
            restart_epoch=restart_epoch,
            planning_decoder_target=_REGRESSION_DECODER,
            unicycle_action_config=None,
            path_config=None,
        ),
    )
    torch.manual_seed(0)
    config = small_bevformer(config)
    policy = BevformerPolicy(PolicyConfig(bevformer_config=config))
    policy.initialize()
    return policy.train()


def _trajectory(policy: BevformerPolicy) -> torch.Tensor:
    torch.manual_seed(1)
    canvas = torch.randint(0, 256, (1, 3, 2 * _ROW_HEIGHT, _WIDTH), dtype=torch.uint8)
    trajectory = policy(_features(canvas, 2), _navigation()).trajectory
    assert trajectory is not None
    assert trajectory.shape[-1] == len(PoseSE2Index)
    return trajectory


def _gradient_sums(policy: BevformerPolicy) -> tuple[float, float]:
    """The summed absolute gradients of the BEV encoder and of the planning decoder from the trajectory alone."""
    policy.zero_grad(set_to_none=True)
    _trajectory(policy).square().sum().backward()
    sums = [
        sum(float(parameter.grad.abs().sum()) for parameter in module.parameters() if parameter.grad is not None)
        for module in (policy.bev_encoder, policy.planning_decoder)
    ]
    return sums[0], sums[1]


@pytest.mark.parametrize("num_fusion_registers", [0, 8])
def test_restart_gates_the_backbone_gradient_and_restarts_the_decoder(num_fusion_registers: int) -> None:
    policy = _policy(_RESTART_EPOCH, num_fusion_registers)
    assert policy.on_train_epoch_start(0) == []
    backbone_gradient, planner_gradient = _gradient_sums(policy)
    assert backbone_gradient == 0.0
    assert planner_gradient > 0.0

    before = {name: tensor.clone() for name, tensor in policy.state_dict().items()}
    assert policy.on_train_epoch_start(_RESTART_EPOCH - 1) == []
    restarted = policy.on_train_epoch_start(_RESTART_EPOCH)
    assert {id(parameter) for parameter in restarted} == {id(p) for p in policy.planning_decoder.parameters()}
    after = policy.state_dict()
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed
    assert all(name.startswith("planning_decoder.") for name in changed)

    backbone_gradient, _ = _gradient_sums(policy)
    assert backbone_gradient > 0.0
    assert policy.on_train_epoch_start(_RESTART_EPOCH + 1) == []


def test_restart_keeps_the_forward_pass() -> None:
    policy = _policy(_RESTART_EPOCH).eval()
    with torch.no_grad():
        policy.on_train_epoch_start(0)
        gated = _trajectory(policy)
        policy.on_train_epoch_start(_RESTART_EPOCH + 1)
        opened = _trajectory(policy)
    torch.testing.assert_close(gated, opened, atol=0.0, rtol=0.0)


def test_no_restart_epoch_registers_no_gate() -> None:
    policy = _policy(None)
    assert "planning_gradient_gate" not in dict(policy.named_buffers())
    assert policy.on_train_epoch_start(0) == []
    backbone_gradient, _ = _gradient_sums(policy)
    assert backbone_gradient > 0.0
