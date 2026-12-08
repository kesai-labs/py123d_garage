# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The policy's own session tensor builder matches the full sample build, without touching the sensors or BEV labels."""

from __future__ import annotations

from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from py123d.api import SceneAPI

from py123d_garage.api.abstract_policy import AbstractPolicy
from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.config.schema.policy.base_bev_config import DetrConfig
from py123d_garage.config.schema.policy.policy_config import PolicyConfig
from py123d_garage.config.schema.policy.transfuser_config import BevEncoderConfig, TransfuserConfig
from py123d_garage.policy.base_bev import base_bev_policy
from py123d_garage.policy.base_bev.perception_decoder.bev_semantic_decoder import BevSemanticLabels
from py123d_garage.policy.transfuser import transfuser_policy
from py123d_garage.policy.transfuser.transfuser_policy import TransfuserPolicy


def _policy() -> TransfuserPolicy:
    config = TransfuserConfig(
        # The DETR head is not under test here.
        image_detr_config=DetrConfig(use_detr=False),
        trajectory_offsets_us=uniform_offsets_us(100_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        bev_encoder_config=BevEncoderConfig(vision_encoder_pretrained=False),
    )
    return TransfuserPolicy(PolicyConfig(transfuser_config=config))


def _fake_builders(monkeypatch: pytest.MonkeyPatch, policy: TransfuserPolicy, sensors_built: list[str]) -> None:
    """Ego and route builders returning fixed tensors; the sensor and BEV label builders record their calls."""
    config = policy.policy_config
    generator = torch.Generator().manual_seed(0)
    fixed = {
        "build_velocity": torch.tensor([3.0]),
        "build_velocity_vector": torch.tensor([3.0, 0.1]),
        "build_acceleration_vector": torch.tensor([0.2, 0.0]),
        "build_ego_history": torch.zeros(2, 3),
        "build_trajectory_label": torch.randn(config.trajectory_num_steps, 3, generator=generator),
        "build_path_label": torch.randn(4, 3, generator=generator),
    }
    for name, tensor in fixed.items():
        monkeypatch.setattr(base_bev_policy, name, lambda *_args, _tensor=tensor, **_kwargs: _tensor)

    def record(name: str, result: object):
        def build(*_args: object, **_kwargs: object) -> object:
            sensors_built.append(name)
            return result

        return build

    wide = policy._wide_config.lidar_config  # pyright: ignore[reportPrivateUsage]
    wide_labels = BevSemanticLabels(
        bev_semantic=torch.zeros(wide.bev_height_pixel, wide.bev_width_pixel, dtype=torch.uint8),
        bev_semantic_has_map=torch.tensor(True),
        bev_semantic_has_box_annotations=torch.tensor(True),
    )
    for name, result in (
        ("camera_frame_rows", []),
        ("anchor_ego_state_se3", None),
        ("extract_relative_bounding_boxes", (np.zeros((0, 5)), [], np.zeros(0))),
        ("box_lidar_points", np.zeros(0)),
        ("box_track_tokens", []),
        ("build_camera_geometry", (torch.eye(4)[None, None], torch.zeros(1, 1, 4))),
        ("build_camera_feature", torch.zeros(3, 2, 2, dtype=torch.uint8)),
        ("build_lidar_feature", torch.zeros(1, 2, 2)),
        ("build_bev_labels", (wide_labels, None)),
        ("build_perspective_labels", (None, None)),
    ):
        # The LiDAR raster is TransFuser's own; the other builders are the shared BEV policy's.
        module = transfuser_policy if name == "build_lidar_feature" else base_bev_policy
        monkeypatch.setattr(module, name, record(name, result))
    monkeypatch.setattr(
        NavigationConditioning,
        "from_scene",
        staticmethod(
            lambda *_args, **_kwargs: NavigationConditioning(
                target_points=torch.tensor([[45.0, 1.0]]),
                target_point_headings=torch.tensor([0.1]),
            ),
        ),
    )


def test_session_tensors_match_the_full_build_without_sensor_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = _policy()
    sensors_built: list[str] = []
    _fake_builders(monkeypatch, policy, sensors_built)
    scene = cast(SceneAPI, MagicMock(spec=SceneAPI))

    tensors = policy.build_session_tensors(scene, {})

    assert sensors_built == []
    assert tensors.keys() == policy.session_cache_names()
    full = AbstractPolicy.build_session_tensors(policy, scene, {})
    assert sensors_built
    assert full.keys() == tensors.keys()
    for name in full:
        torch.testing.assert_close(tensors[name], full[name], msg=name)


def test_cached_session_tensors_are_taken_as_is(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = _policy()
    _fake_builders(monkeypatch, policy, [])
    scene = cast(SceneAPI, MagicMock(spec=SceneAPI))
    cached = {name: tensor.clone() for name, tensor in policy.build_session_tensors(scene, {}).items()}

    tensors = policy.build_session_tensors(scene, cached)

    for name, tensor in cached.items():
        assert tensors[name] is tensor, name
