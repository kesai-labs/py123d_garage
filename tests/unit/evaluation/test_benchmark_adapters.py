# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The frame conventions of the HUGSIM, Odyssey and NavSafe adapters, without the benchmarks installed."""

from __future__ import annotations

import importlib
import math
import sys
import types
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml
from py123d.datatypes import CameraID, PinholeCameraMetadata, PinholeDistortion, PinholeIntrinsics
from py123d.geometry import PoseSE3
from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_EGO_STATE_SE3_METADATA

from py123d_garage.evaluation.alpasim.help.plan import CachedPlan


def _stub_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    agents = types.ModuleType("agents")
    agents_client = types.ModuleType("agents.client")
    agents_client.serve = lambda *args, **kwargs: None  # type: ignore[attr-defined]
    odyssey_bridge = types.ModuleType("odyssey_bridge")
    ipc_common = types.ModuleType("odyssey_bridge.ipc_common")
    planners = types.ModuleType("odyssey_bridge.planners")
    planners_base = types.ModuleType("odyssey_bridge.planners.base")
    planners_base.RIG_CAMERAS = ["CAM_F0"]  # type: ignore[attr-defined]
    planners_base.NavsimPlanner = type("NavsimPlanner", (), {})  # type: ignore[attr-defined]
    route_sidecar = types.ModuleType("odyssey_bridge.route_sidecar")
    route_sidecar.StaticRouteCenterline = type("StaticRouteCenterline", (), {})  # type: ignore[attr-defined]
    odyssey_bridge.ipc_common = ipc_common  # type: ignore[attr-defined]
    for name, module in {
        "agents": agents,
        "agents.client": agents_client,
        "odyssey_bridge": odyssey_bridge,
        "odyssey_bridge.ipc_common": ipc_common,
        "odyssey_bridge.planners": planners,
        "odyssey_bridge.planners.base": planners_base,
        "odyssey_bridge.route_sidecar": route_sidecar,
    }.items():
        if name not in sys.modules or (
            isinstance(sys.modules[name], types.ModuleType)
            and name.startswith(
                ("agents", "odyssey_bridge"),
            )
        ):
            monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def hugsim(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    _stub_modules(monkeypatch)
    monkeypatch.delitem(sys.modules, "py123d_garage.evaluation.hugsim.agent", raising=False)
    return importlib.import_module("py123d_garage.evaluation.hugsim.agent")


@pytest.fixture
def odyssey(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    _stub_modules(monkeypatch)
    monkeypatch.delitem(sys.modules, "py123d_garage.evaluation.odyssey.planner", raising=False)
    return importlib.import_module("py123d_garage.evaluation.odyssey.planner")


@pytest.fixture
def navsafe() -> types.ModuleType:
    return importlib.import_module("py123d_garage.evaluation.navsafe.agent")


def _plan_along(start_xy: tuple[float, float], yaw: float, speed_mps: float, turn_left_mps: float = 0.0) -> CachedPlan:
    times_s = np.arange(0.0, 8.01, 0.1, dtype=np.float64)
    forward = np.array([math.cos(yaw), math.sin(yaw)])
    left = np.array([-math.sin(yaw), math.cos(yaw)])
    positions = (
        np.asarray(start_xy)[None, :]
        + speed_mps * times_s[:, None] * forward[None, :]
        + turn_left_mps * times_s[:, None] * left[None, :]
    )
    return CachedPlan(
        created_time_us=0,
        times_s=times_s,
        positions_xy=positions,
        yaws=np.full(times_s.shape, yaw, dtype=np.float64),
    )


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, -2.5])
def test_hugsim_plan_is_right_forward_of_the_ego(hugsim: types.ModuleType, yaw: float) -> None:
    ego = np.array([10.0, -4.0, 0.0, yaw])
    straight = hugsim._plan_in_ego_frame(_plan_along((10.0, -4.0), yaw, 10.0), ego, time_us=0)
    np.testing.assert_allclose(straight[:, 0], 0.0, atol=1e-9)
    np.testing.assert_allclose(straight[:, 1], 5.0 * np.arange(1, 9), atol=1e-9)
    drifting_left = hugsim._plan_in_ego_frame(_plan_along((10.0, -4.0), yaw, 10.0, turn_left_mps=2.0), ego, 0)
    assert np.all(drifting_left[:, 0] < 0.0), "HUGSIM's first column is to the right, so a plan to the left is negative"


def test_hugsim_plan_samples_after_the_current_time(hugsim: types.ModuleType) -> None:
    plan = _plan_along((0.0, 0.0), 0.0, 10.0)
    ego_one_second_later = np.array([10.0, 0.0, 0.0, 0.0])
    samples = hugsim._plan_in_ego_frame(plan, ego_one_second_later, time_us=1_000_000)
    np.testing.assert_allclose(samples[:, 1], 5.0 * np.arange(1, 9), atol=1e-9)


@pytest.mark.parametrize("yaw", [0.0, math.pi / 2, 3.0])
def test_odyssey_plan_is_x_forward_y_left(odyssey: types.ModuleType, yaw: float) -> None:
    ego = np.array([3.0, 7.0, 0.0, yaw])
    poses = odyssey._plan_in_ego_frame(_plan_along((3.0, 7.0), yaw, 5.0, turn_left_mps=1.0), ego, 0, num_poses=40)
    ticks_s = np.arange(1, 41) * 0.1
    np.testing.assert_allclose(poses[:, 0], 5.0 * ticks_s, atol=1e-9)
    np.testing.assert_allclose(poses[:, 1], 1.0 * ticks_s, atol=1e-9)
    np.testing.assert_allclose(poses[:, 2], 0.0, atol=1e-9)


def test_odyssey_plan_heading_wraps_into_pi(odyssey: types.ModuleType) -> None:
    plan = _plan_along((0.0, 0.0), math.pi - 0.05, 1.0)
    plan = CachedPlan(plan.created_time_us, plan.times_s, plan.positions_xy, plan.yaws + np.linspace(0.0, 0.2, 81))
    poses = odyssey._plan_in_ego_frame(plan, np.array([0.0, 0.0, 0.0, -math.pi + 0.05]), 0, num_poses=10)
    expected = -0.1 + 0.2 * np.arange(1, 11) / 80
    np.testing.assert_allclose(poses[:, 2], expected, atol=1e-9)


def test_hugsim_ego_state_puts_the_rear_axle_on_the_box_reference(hugsim: types.ModuleType) -> None:
    yaw = 0.7
    info = {"ego_box": [12.0, -3.0, 0.4, 4.5, 2.0, 1.6, yaw], "ego_velo": 8.0, "accelerate": -1.5}
    state = hugsim._ego_state(info, timestamp_us=500_000, metadata=NUPLAN_EGO_STATE_SE3_METADATA)
    assert state.rear_axle_se3.x == pytest.approx(12.0)
    assert state.rear_axle_se3.y == pytest.approx(-3.0)
    assert state.rear_axle_se3.yaw == pytest.approx(yaw)
    assert state.dynamic_state_se3.velocity_3d.x == pytest.approx(8.0)
    assert state.dynamic_state_se3.acceleration_3d.x == pytest.approx(-1.5)
    assert state.timestamp.time_us == 500_000


def test_odyssey_ego_state_keeps_the_ego2global_pose(odyssey: types.ModuleType) -> None:
    ego2global = np.eye(4)
    ego2global[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    ego2global[:3, 3] = [100.0, 50.0, 2.0]
    frame = {"ego2global": ego2global, "ego_dynamic_state": [6.0, 0.5, 1.0, 0.0]}
    state = odyssey._ego_state(frame, timestamp_us=0)
    assert state.rear_axle_se3.x == pytest.approx(100.0)
    assert state.rear_axle_se3.y == pytest.approx(50.0)
    assert state.rear_axle_se3.yaw == pytest.approx(math.pi / 2)
    assert state.dynamic_state_se3.velocity_3d.x == pytest.approx(6.0)
    assert state.dynamic_state_se3.velocity_3d.y == pytest.approx(0.5)


@pytest.mark.parametrize("heading", [0.0, 1.2, -2.9])
def test_navsafe_ego_state_turns_world_motion_into_the_vehicle_frame(navsafe: types.ModuleType, heading: float) -> None:
    speed, lateral = 9.0, 0.3
    world_velocity = [
        speed * math.cos(heading) - lateral * math.sin(heading),
        speed * math.sin(heading) + lateral * math.cos(heading),
    ]
    request: dict[str, Any] = {
        "heading": heading,
        "position_xy": [20.0, 30.0],
        "velocity_xy": world_velocity,
        "acceleration_xy": [0.0, 0.0],
        "yaw_rate": 0.1,
    }
    state = navsafe._ego_state(request, timestamp_us=0)
    assert state.dynamic_state_se3.velocity_3d.x == pytest.approx(speed)
    assert state.dynamic_state_se3.velocity_3d.y == pytest.approx(lateral)
    assert state.dynamic_state_se3.angular_velocity.z == pytest.approx(0.1)
    assert state.center_se3.x == pytest.approx(20.0)
    assert state.center_se3.y == pytest.approx(30.0)
    rear_axle_offset = NUPLAN_EGO_STATE_SE3_METADATA.rear_axle_to_center_longitudinal
    assert state.rear_axle_se3.x == pytest.approx(20.0 - rear_axle_offset * math.cos(heading))
    assert state.rear_axle_se3.y == pytest.approx(30.0 - rear_axle_offset * math.sin(heading))


def _write_nuplan_rig(directory: Path) -> PinholeCameraMetadata:
    camera = PinholeCameraMetadata(
        camera_name="CAM_F0",
        camera_id=CameraID.PCAM_F0,
        intrinsics=PinholeIntrinsics(fx=1545.0, fy=1545.0, cx=960.0, cy=560.0),
        distortion=PinholeDistortion(k1=-0.356123, k2=0.172545, p1=-0.00213, p2=0.000464, k3=-0.05231),
        width=1920,
        height=1080,
        camera_to_imu_se3=PoseSE3.identity(),
        is_undistorted=False,
    )
    rig = {"dataset": "nuplan", "modalities": {"camera.pcam_f0": camera.to_dict()}}
    (directory / "sensor_rig_nuplan.yaml").write_text(yaml.safe_dump(rig))
    (directory / "model_0.pth").touch()
    return camera


def test_hugsim_camera_warp_keeps_the_render_center(
    hugsim: types.ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig_camera = _write_nuplan_rig(tmp_path)
    monkeypatch.setenv("CHECKPOINT_FILE", str(tmp_path / "model_0.pth"))
    width, height = 1280, 720
    fovx = 2 * math.atan(width / 2 / 1000.0)
    fovy = 2 * math.atan(height / 2 / 1000.0)
    camera_params = {
        "intrinsic": {"W": width, "H": height, "fovx": fovx, "fovy": fovy, "cx": width / 2, "cy": height / 2},
        "v2c": np.eye(4),
    }
    metadata, warp = hugsim._camera_metadata(camera_params)
    assert warp is not None
    map_x, map_y = warp
    assert rig_camera.intrinsics is not None
    scale = 1000.0 / rig_camera.intrinsics.fx
    assert metadata.intrinsics.fx == pytest.approx(1000.0)
    assert (metadata.width, metadata.height) == (round(1920 * scale), round(1080 * scale))
    assert metadata.distortion is not None
    assert not metadata.is_undistorted
    center_x, center_y = round(metadata.intrinsics.cx), round(metadata.intrinsics.cy)
    assert map_x[center_y, center_x] == pytest.approx(width / 2, abs=1.0)
    assert map_y[center_y, center_x] == pytest.approx(height / 2, abs=1.0)
    corner_radius_render = math.hypot(map_x[0, 0] - width / 2, map_y[0, 0] - height / 2)
    corner_radius_image = math.hypot(metadata.intrinsics.cx, metadata.intrinsics.cy)
    assert corner_radius_render > corner_radius_image, "the barrel lens shows the render's periphery compressed"
    warped = cv2.remap(np.full((height, width), 255, np.uint8), map_x, map_y, cv2.INTER_LINEAR)
    assert warped[center_y, center_x] == 255
