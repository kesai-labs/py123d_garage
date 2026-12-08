# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""BEVFormer camera geometry: the pillar projection against py123d's lenses, the distortion fold and the BEV encoder shapes."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest
import torch
from py123d.api import SceneAPI
from py123d.datatypes import (
    BaseCameraMetadata,
    Camera,
    CameraID,
    EgoStateSE3,
    FThetaCameraMetadata,
    FThetaIntrinsics,
    Timestamp,
)
from py123d.geometry import PoseSE3

from py123d_garage.api.abstract_policy_config import uniform_offsets_us
from py123d_garage.config.schema.policy.base_bev_config import CameraConfig, LidarConfig
from py123d_garage.config.schema.policy.bevformer_config import BevEncoderConfig, BevformerConfig
from py123d_garage.policy.base_bev.features import CameraModelIndex, _camera_model_parameters, build_camera_geometry
from py123d_garage.policy.bevformer.bev_encoder import BevEncoder, project_pillars
from py123d_garage.py123d_help.scene_readers import CameraFrame
from tests.unit.policy.base_bev.camera_geometry import _NUPLAN_DISTORTION, _pinhole


# nuPlan's CAM_F0 lens, whose radial distortion turns back at a normalized radius of about 1.265.
def _ftheta() -> FThetaCameraMetadata:
    return FThetaCameraMetadata(
        camera_name="camera_front_wide_120fov",
        camera_id=CameraID.FTCAM_F0,
        intrinsics=FThetaIntrinsics(
            cx=961.27124,
            cy=753.274353,
            fw_poly=np.array([0.0, 931.761294, 32.987987, -72.829566, 22.720089, 0.0]),
            bw_poly=np.array([0.0, 1.0741659e-3, -4.5748863e-8, 1.0254764e-10, -3.2366949e-14, 0.0]),
        ),
        width=1920,
        height=1080,
        camera_to_imu_se3=PoseSE3.identity(),
    )


def _project_in_camera_frame(
    points_camera: npt.NDArray[np.float64],
    metadata: BaseCameraMetadata,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Projects camera-frame points with project_pillars and returns pixel coordinates as py123d counts them."""
    camera_model = torch.as_tensor(_camera_model_parameters(metadata), dtype=torch.float32)
    locations, visible = project_pillars(
        torch.as_tensor(points_camera, dtype=torch.float32),
        torch.eye(4).expand(1, 1, 1, 4, 4),
        camera_model.expand(1, 1, 1, -1),
    )
    size = np.array([metadata.width, metadata.height])
    return locations[0, 0, 0].double().numpy() * size - 0.5, visible[0, 0, 0].numpy()


def _points_in_front(max_tangent: float) -> npt.NDArray[np.float64]:
    generator = np.random.default_rng(0)
    depth = generator.uniform(2.0, 60.0, 500)
    tangents = generator.uniform(-max_tangent, max_tangent, (500, 2))
    return np.column_stack([tangents * depth[:, None], depth])


@pytest.mark.parametrize(
    ("metadata", "max_tangent"),
    [
        (_pinhole(None), 1.5),
        (_pinhole(_NUPLAN_DISTORTION), 0.85),
        (_ftheta(), 1.5),
    ],
    ids=["pinhole", "pinhole_distorted", "ftheta"],
)
def test_projection_matches_py123d(metadata: BaseCameraMetadata, max_tangent: float) -> None:
    points_camera = _points_in_front(max_tangent)
    pixels, visible = _project_in_camera_frame(points_camera, metadata)
    expected_pixels, expected_visible, _ = metadata.project_to_image(points_camera)
    np.testing.assert_allclose(pixels, expected_pixels, atol=0.05)
    assert visible.any()
    np.testing.assert_array_equal(visible, expected_visible)


def test_fold_radius_of_nuplan_lens() -> None:
    parameters = _camera_model_parameters(_pinhole(_NUPLAN_DISTORTION))
    assert np.sqrt(parameters[CameraModelIndex.MAX_RADIUS_SQUARED]) == pytest.approx(1.265, abs=1e-3)
    assert np.isinf(_camera_model_parameters(_pinhole(None))[CameraModelIndex.MAX_RADIUS_SQUARED])
    assert np.isinf(_camera_model_parameters(_ftheta())[CameraModelIndex.MAX_RADIUS_SQUARED])


def test_point_past_the_distortion_fold_is_not_visible_and_points_outside() -> None:
    metadata = _pinhole(_NUPLAN_DISTORTION)
    # 60 degrees to the side, outside the image, which the distortion polynomial folds back near its center.
    points_camera = np.array([[np.tan(np.radians(60.0)) * 10.0, 0.0, 10.0]])
    _, folded_inside, _ = metadata.project_to_image(points_camera)
    assert folded_inside[0]
    _, visible = _project_in_camera_frame(points_camera, metadata)
    assert not visible[0]
    camera_model = torch.as_tensor(_camera_model_parameters(metadata), dtype=torch.float32)
    locations, _ = project_pillars(
        torch.as_tensor(points_camera, dtype=torch.float32),
        torch.eye(4).expand(1, 1, 1, 4, 4),
        camera_model.expand(1, 1, 1, -1),
    )
    assert (locations == -1.0).all()


def test_point_level_with_the_camera_projects_to_a_finite_location() -> None:
    # A depth of 1e-7 m makes the normalized radius overflow nuPlan's distortion polynomial in fp32.
    points_camera = np.array([[30.0, 0.0, 1e-7], [-30.0, 2.0, -1e-7], [0.0, 0.0, 0.0]])
    _, visible = _project_in_camera_frame(points_camera, _pinhole(_NUPLAN_DISTORTION))
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    locations, _ = project_pillars(
        torch.as_tensor(points_camera, dtype=torch.float32),
        torch.eye(4).expand(1, 1, 1, 4, 4),
        camera_model.expand(1, 1, 1, -1),
    )
    assert torch.isfinite(locations).all()
    assert not visible.any()


def _camera_frame(metadata: BaseCameraMetadata) -> Camera:
    return Camera(
        metadata=metadata,
        image=np.zeros((metadata.height, metadata.width, 3), dtype=np.uint8),
        camera_to_global_se3=PoseSE3.identity(),
        timestamp=Timestamp.from_us(0),
    )


def _scene() -> SceneAPI:
    scene_api = MagicMock(spec=SceneAPI)
    ego_state = MagicMock(spec=EgoStateSE3)
    ego_state.metadata = SimpleNamespace(rear_axle_to_center_vertical=0.8, half_height=0.9)
    ego_state.rear_axle_se3 = PoseSE3.identity()
    scene_api.get_ego_state_se3_at_iteration.return_value = ego_state
    # No front camera frame: the scene is anchored at its sync row.
    scene_api.get_camera_metadatas.return_value = {}
    return scene_api


def test_camera_geometry_rows_and_ground() -> None:
    rows: list[list[CameraFrame]] = [[_camera_frame(_pinhole(None)), _camera_frame(_ftheta())] for _ in range(2)]
    camera_from_bev, camera_model = build_camera_geometry(_scene(), rows, BevformerConfig())
    assert camera_from_bev.shape == (2, 2, 4, 4)
    assert camera_model.shape == (2, 2, len(CameraModelIndex))
    assert camera_model[:, 1, CameraModelIndex.IS_FTHETA].eq(1.0).all()
    # The BEV origin is the ground below the rear axle, half the vehicle height below its center.
    torch.testing.assert_close(camera_from_bev[0, 0, :3, 3], torch.tensor([0.0, 0.0, -0.1]))


def test_camera_geometry_rejects_cameras_of_different_size() -> None:
    rows: list[list[CameraFrame]] = [
        [_camera_frame(_pinhole(None)), _camera_frame(_pinhole(None, width=1600, height=900))],
    ]
    with pytest.raises(ValueError, match="one image size"):
        build_camera_geometry(_scene(), rows, BevformerConfig())


@pytest.mark.parametrize("bev_cell_size_m", [2.0, 1.0])
def test_backbone_shapes(bev_cell_size_m: float) -> None:
    config = BevformerConfig(
        bev_encoder_config=BevEncoderConfig(bev_cell_size_m=bev_cell_size_m, num_fusion_registers=4),
        trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(image_width=128, image_height=128, past_camera_offset_us=1_000_000),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    bev_encoder = BevEncoder(config, vision_encoder_pretrained=False).eval()
    batch, num_frames, num_views = 2, 2, 2
    camera_from_ego = torch.eye(4)
    camera_from_ego[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    with torch.no_grad():
        encoding = bev_encoder(
            torch.rand(batch, 3, 128, 128) * 255.0,
            camera_from_ego.expand(batch, num_frames, num_views, 4, 4),
            camera_model.expand(batch, num_frames, num_views, -1),
        )
        bev, image_features, registers = encoding.bev, encoding.image, encoding.registers
        assert bev_encoder.top_down is not None
        bev_head_features = bev_encoder.top_down(bev)
    assert bev.shape == (batch, 512, 8, 8)
    # DINOv2 ViT-S/14 on 252 x 350 tiles: 384 channels on an 18 x 25 grid per view.
    assert image_features.shape == (batch, 384, 18, 25 * num_views)
    assert registers is not None
    assert registers.shape == (
        batch,
        config.bev_encoder_config.num_fusion_registers,
        config.bev_encoder_config.embed_dims,
    )
    assert bev_head_features.shape[0] == batch
    assert torch.isfinite(bev).all()


def test_fusion_registers_are_returned_beside_the_bev() -> None:
    """The registers come back as one row per sample, with the BEV unchanged in shape."""
    num_registers = 8
    config = BevformerConfig(
        bev_encoder_config=BevEncoderConfig(num_fusion_registers=num_registers),
        trajectory_offsets_us=uniform_offsets_us(500_000, 4_000_000),
        required_target_point_distances_m=[45.0],
        camera_config=CameraConfig(image_width=128, image_height=128, past_camera_offset_us=1_000_000),
        lidar_config=LidarConfig(bev_min_x_m=0.0, bev_max_x_m=64.0, bev_min_y_m=-32.0, bev_max_y_m=32.0),
    )
    bev_encoder = BevEncoder(config, vision_encoder_pretrained=False).eval()
    batch, num_frames, num_views = 2, 2, 2
    camera_from_ego = torch.eye(4)
    camera_from_ego[:3, :3] = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    camera_model = torch.as_tensor(_camera_model_parameters(_pinhole(_NUPLAN_DISTORTION)), dtype=torch.float32)
    with torch.no_grad():
        encoding = bev_encoder(
            torch.rand(batch, 3, 128, 128) * 255.0,
            camera_from_ego.expand(batch, num_frames, num_views, 4, 4),
            camera_model.expand(batch, num_frames, num_views, -1),
        )
        bev, registers = encoding.bev, encoding.registers
    assert registers is not None
    assert registers.shape == (batch, num_registers, config.bev_encoder_config.embed_dims)
    assert bev.shape == (batch, 512, 8, 8)
    assert torch.isfinite(registers).all()
