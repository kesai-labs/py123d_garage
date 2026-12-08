# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""The agent HUGSIM's closed_loop.py launches for an episode, driving every simulation step with one garage policy."""

from __future__ import annotations

import contextlib
import math
import os
import pickle
import socket
import sys
import traceback
from pathlib import Path
from typing import Any, Final, cast

import cv2
import jaxtyping as jt
import numpy as np
import numpy.typing as npt
import torch
import yaml
from agents.client import serve
from py123d.api.scene.arrow.utils.route_utils import compute_route_data
from py123d.datatypes import (
    Camera,
    CameraID,
    DynamicStateSE3,
    EgoStateSE3,
    EgoStateSE3Metadata,
    LogMetadata,
    ModalityType,
    PinholeCameraMetadata,
    PinholeIntrinsics,
    Timestamp,
    camera_metadata_from_dict,
)
from py123d.datatypes.metadata.route_metadata import RouteMetadata
from py123d.datatypes.modalities.base_modality import get_modality_key
from py123d.geometry import PoseSE3, Vector3D
from py123d.geometry.transform import rel_to_abs_se3
from py123d.parser.nuplan.utils.nuplan_constants import NUPLAN_EGO_STATE_SE3_METADATA

from py123d_garage.api.abstract_policy import AnyPolicy
from py123d_garage.api.abstract_policy_tensors import NavigationConditioning
from py123d_garage.common.config_help import load_evaluation_config
from py123d_garage.config.schema.evaluation.hugsim_config import HugsimBenchmarkConfig
from py123d_garage.evaluation.alpasim.help.plan import CachedPlan, make_plan
from py123d_garage.evaluation.help.policy_building import build_evaluation_policy
from py123d_garage.py123d_help.misc import provided_route_source_info
from py123d_garage.py123d_help.scene_api.online_scene_api import OnlineSceneAPI

# hugsim.sh adds nuPlan's front camera, without its lens, to the rig HUGSIM renders on every dataset. HUGSIM places
# every camera of the rig relative to the rig's own front camera.
_DATASET: Final[str] = "nuplan"
_CAMERA_NAME: Final[str] = "NUPLAN_FRONT_F0"
_ANCHOR_CAMERA_NAME: Final[str] = "CAM_FRONT"
_CAMERA_ID: Final[CameraID] = CameraID.PCAM_F0
# HUGSIM tracks and scores the plan as positions 0.5 s apart; its baselines plan 4 s.
_PLAN_INTERVAL_S: Final[float] = 0.5
_NUM_PLAN_POSES: Final[int] = 8
# The route of the recorded drive has a vertex every meter.
_ROUTE_RESOLUTION_M: Final[float] = 1.0
# The ego's vertex is searched this far past its last one only, so the ego stays put where the route crosses itself.
_ROUTE_SEARCH_VERTICES: Final[int] = 50


def load_policy(checkpoint_file: str, device: torch.device) -> tuple[AnyPolicy, int]:
    """
    Builds the policy from the checkpoint and its config.yaml.

    Args:
        checkpoint_file: the policy checkpoint.
        device: the device the policy runs on.

    Returns:
        the policy in eval mode on the device, and the benchmark's replan interval in microseconds.
    """
    config = load_evaluation_config(
        HugsimBenchmarkConfig,
        "evaluate_hugsim",
        args=[f"policy_config.evaluation_checkpoint_files=[{checkpoint_file}]"],
    )
    policy = build_evaluation_policy(config.policy_config)
    policy.verify_contract(benchmark_config=config)
    return policy.to(device).eval(), config.replan_interval_us


class GarageAgent:
    """Plans with a garage policy every replan interval and answers with the stored plan on the steps between."""

    def __init__(
        self,
        policy: AnyPolicy,
        replan_interval_us: int,
        device: torch.device,
        episode_dir: Path,
        target_points: bool,
    ) -> None:
        """
        Starts an episode with a built policy.

        Args:
            policy: the policy, in eval mode on the device.
            replan_interval_us: time between the policy's plans.
            device: the device the policy runs on.
            episode_dir: the episode folder, which names the dataset and the scene.
            target_points: True plans with target points on the drive the scene was recorded on; False plans without
                navigation intent.
        """
        self._policy = policy
        self._device = device
        self._episode_dir = episode_dir
        self._replan_interval_us = replan_interval_us
        self._target_points = target_points
        self._route: RouteMetadata | None = None
        self._route_vertex = 0
        self._scene_api: OnlineSceneAPI | None = None
        self._camera_metadata: PinholeCameraMetadata | None = None
        self._lens_maps: tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]] | None = None
        self._ego_metadata: EgoStateSE3Metadata | None = None
        self._plan: CachedPlan | None = None

    def step(
        self,
        obs: dict[str, dict[str, npt.NDArray[Any]]],
        info: dict[str, Any],
    ) -> jt.Float64[npt.NDArray[np.float64], "num_poses 2"]:
        """
        Observes the newest step and answers with the stored plan, replanning once it is replan_interval_us old.

        Args:
            obs: the rendered images by channel and camera.
            info: the simulator's state of the step.

        Returns:
            the planned (right, forward) positions in the current ego frame, one every 0.5 s from 0.5 s on.
        """
        time_us = round(info["timestamp"] * 1e6)
        render: jt.UInt8[npt.NDArray[np.uint8], "render_height render_width 3"] = obs["rgb"][_CAMERA_NAME]
        if self._scene_api is None:
            step_us = round(info["dt"] * 1e6)
            self._camera_metadata, self._lens_maps = _camera_metadata(info["cam_params"][_CAMERA_NAME])
            self._ego_metadata = _ego_metadata(
                self._camera_metadata,
                _camera_height_m(self._episode_dir, info["cam_params"]),
            )
            self._scene_api = OnlineSceneAPI(
                log_metadata=LogMetadata(dataset=_DATASET, split="", log_name="", location=None),
                modality_metadatas={
                    get_modality_key(ModalityType.EGO_STATE_SE3): self._ego_metadata,
                    get_modality_key(ModalityType.CAMERA, _CAMERA_ID): self._camera_metadata,
                },
                iteration_interval_us=step_us,
                num_history_iterations=math.ceil(self._policy.policy_config.required_history_duration_us / step_us),
            )
            # The episode opens with no past ego states, so the first one fills the history.
            for past_step in range(1, self._scene_api.num_history_iterations + 1):
                past_us = time_us - past_step * step_us
                self._scene_api.append(
                    past_us,
                    {get_modality_key(ModalityType.EGO_STATE_SE3): _ego_state(info, past_us, self._ego_metadata)},
                )
            if self._target_points:
                self._route = _recorded_route(self._episode_dir)
                self._scene_api.set_route(self._route)
                # The episode starts anywhere on the recorded drive, so the first search covers the whole route.
                self._route_vertex = int(
                    np.argmin(
                        np.linalg.norm(
                            self._route.polyline_xyz[:, :2] - np.asarray(info["ego_box"][:2], dtype=np.float64),
                            axis=1,
                        ),
                    ),
                )
        assert self._camera_metadata is not None, "the first step builds the camera metadata"
        assert self._lens_maps is not None, "the first step builds the lens maps"
        assert self._ego_metadata is not None, "the first step builds the ego metadata"
        ego_state = _ego_state(info, time_us, self._ego_metadata)
        image = cast(
            "npt.NDArray[np.uint8]",
            cv2.remap(render, self._lens_maps[0], self._lens_maps[1], interpolation=cv2.INTER_LINEAR),
        )
        ego_pose = ego_state.rear_axle_se3
        route_progress_m = 0.0
        if self._route is not None:
            vertices_ahead_xy = self._route.polyline_xyz[
                self._route_vertex : self._route_vertex + _ROUTE_SEARCH_VERTICES + 1,
                :2,
            ]
            self._route_vertex += int(
                np.argmin(np.linalg.norm(vertices_ahead_xy - np.array([ego_pose.x, ego_pose.y]), axis=1)),
            )
            route_progress_m = float(self._route.polyline_arc_m[self._route_vertex])

        self._scene_api.append(
            time_us,
            {
                get_modality_key(ModalityType.EGO_STATE_SE3): ego_state,
                get_modality_key(ModalityType.CAMERA, _CAMERA_ID): Camera(
                    metadata=self._camera_metadata,
                    image=image,
                    camera_to_global_se3=rel_to_abs_se3(
                        origin=ego_state.rear_axle_se3,
                        pose_se3=self._camera_metadata.camera_to_imu_se3,
                    ),
                    timestamp=Timestamp.from_us(time_us),
                ),
            },
            route_progress_m=route_progress_m,
        )
        ego_pose_local = np.array([ego_pose.x, ego_pose.y, ego_pose.z, ego_pose.yaw], dtype=np.float64)
        if self._plan is None or time_us - self._plan.created_time_us >= self._replan_interval_us:
            self._plan = self._replan(self._scene_api, ego_pose_local, time_us)
        return _plan_in_ego_frame(self._plan, ego_pose_local, time_us)

    def _replan(
        self,
        scene_api: OnlineSceneAPI,
        ego_pose_local: jt.Float64[npt.NDArray[np.float64], " 4"],
        time_us: int,
    ) -> CachedPlan:
        """
        Runs the policy with target points on the scene's route, or without navigation intent if it has none.

        Args:
            scene_api: the episode's live scene.
            ego_pose_local: the (x, y, z, yaw) of the ego in the global frame.
            time_us: the current simulation time.

        Returns:
            the plan, fixed in the global frame.
        """
        policy_config = self._policy.policy_config
        snapshot = scene_api.snapshot()
        features = self._policy.build_features(snapshot, {}).apply(lambda tensor: tensor.unsqueeze(0))
        # Without a route, and for the points past the route's end, the target points are NaN, which is no intent.
        navigation = NavigationConditioning.from_scene(
            snapshot,
            policy_config.required_target_point_distances_m,
            nan_past_route_end=True,
        ).apply(lambda tensor: tensor.unsqueeze(0))
        with torch.no_grad():
            predictions = self._policy.forward(features.to(self._device), navigation.to(self._device))
        poses_rig = predictions.ego_trajectory_se2[0].float().cpu().numpy().astype(np.float64)
        return make_plan(poses_rig, ego_pose_local, time_us, policy_config.trajectory_offsets_us)


def _ground_file(episode_dir: Path) -> Path:
    """
    The file HUGSIM keeps of the drive a scene was recorded on.

    Args:
        episode_dir: the episode folder, <dataset>_<agent>/<scene>_<difficulty>_<index>.

    Returns:
        the scene's pickle of the recorded camera poses, the camera's height above the road and the commands.
    """
    dataset = episode_dir.parent.name.split("_")[0]
    scene = episode_dir.name.rsplit("_", 2)[0]
    return Path(os.environ["HUGSIM_DATA"]) / "HUGSIM" / "ss" / "scenes" / dataset / scene / "ground_param.pkl"


def _recorded_route(episode_dir: Path) -> RouteMetadata:
    """
    The drive the scene was recorded on, which HUGSIM measures the route completion on.

    Args:
        episode_dir: the episode folder, <dataset>_<agent>/<scene>_<difficulty>_<index>.

    Returns:
        the path of the recorded camera as a route in the frame of the simulator's ego box, a vertex every meter.
    """
    with _ground_file(episode_dir).open("rb") as file:
        camera_to_world, _, _ = pickle.load(file)
    camera_xyz = np.asarray(camera_to_world, dtype=np.float64)[:, :3, 3]
    # A HUGSIM camera pose has x to the right, y down and z forward; the ego box has x forward, y left and z up.
    route_data = compute_route_data(
        np.stack([camera_xyz[:, 2], -camera_xyz[:, 0], -camera_xyz[:, 1]], axis=1),
        _ROUTE_RESOLUTION_M,
    )
    assert route_data is not None, "every HUGSIM scene has recorded camera poses"
    return route_data.to_route_metadata(
        _ROUTE_RESOLUTION_M,
        "provided",
        provided_route_source_info("drive the HUGSIM scene was recorded on"),
    )


def _camera_height_m(episode_dir: Path, cam_params: dict[str, dict[str, Any]]) -> float:
    """
    Height of the rendered camera above the road, which differs per scene: HUGSIM puts its front camera at the
    recorded camera's height, about 1.5 m on nuScenes and KITTI-360 and above 2 m on Waymo and PandaSet, and then
    moves every camera by the cam_rect of the dataset's camera config.

    Args:
        episode_dir: the episode folder, <dataset>_<agent>/<scene>_<difficulty>_<index>.
        cam_params: the cameras' entries in the step's cam_params.

    Returns:
        the height in meters of the rendered camera above the road that HUGSIM seats the scene with.
    """
    dataset = episode_dir.parent.name.split("_")[0]
    with _ground_file(episode_dir).open("rb") as file:
        _, anchor_height_m, _ = pickle.load(file)
    camera_config_file = Path(os.environ["HUGSIM_ROOT"]) / "configs" / "sim" / f"{dataset}_camera.yaml"
    camera_shift = np.asarray(yaml.safe_load(camera_config_file.read_text())["cam_rect"]["trans"], dtype=np.float64)
    mount_to_anchor = cam_params[_ANCHOR_CAMERA_NAME]["v2c"] @ np.linalg.inv(cam_params[_CAMERA_NAME]["v2c"])
    # The y axis of a camera frame points down.
    camera_drop_m = (mount_to_anchor[:3, :3] @ camera_shift + mount_to_anchor[:3, 3])[1]
    return float(anchor_height_m) - float(camera_drop_m)


def _ego_metadata(camera_metadata: PinholeCameraMetadata, camera_height_m: float) -> EgoStateSE3Metadata:
    """
    The ego metadata of the episode, with the ground where the scene has it under the camera.

    Args:
        camera_metadata: the front camera, mounted relative to the vehicle frame.
        camera_height_m: the camera's height above the road.

    Returns:
        nuPlan's vehicle, its vehicle frame at the height above the ground that HUGSIM's camera mount implies.
    """
    nuplan = NUPLAN_EGO_STATE_SE3_METADATA
    vehicle_frame_height_m = camera_height_m - camera_metadata.camera_to_imu_se3.z
    return EgoStateSE3Metadata(
        vehicle_name="hugsim",
        width=nuplan.width,
        length=nuplan.length,
        height=nuplan.height,
        wheel_base=nuplan.wheel_base,
        center_to_imu_se3=PoseSE3(
            x=nuplan.rear_axle_to_center_longitudinal,
            y=0.0,
            z=nuplan.half_height - vehicle_frame_height_m,
            qw=1.0,
            qx=0.0,
            qy=0.0,
            qz=0.0,
        ),
        rear_axle_to_imu_se3=PoseSE3.identity(),
    )


def _ego_state(info: dict[str, Any], timestamp_us: int, metadata: EgoStateSE3Metadata) -> EgoStateSE3:
    """
    Turns the simulator's ego box and speed into an EgoStateSE3.

    Args:
        info: the simulator's state of the step.
        timestamp_us: the time to stamp the state with.
        metadata: the episode's ego metadata.

    Returns:
        the ego state, its rear axle at the box's reference point.
    """
    x, y, z, _, _, _, yaw = (float(value) for value in info["ego_box"])
    ego_to_global = np.eye(4)
    ego_to_global[:2, :2] = [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
    ego_to_global[:3, 3] = [x, y, z]
    return EgoStateSE3.from_rear_axle(
        rear_axle_se3=PoseSE3.from_transformation_matrix(ego_to_global),
        metadata=metadata,
        timestamp=Timestamp.from_us(timestamp_us),
        dynamic_state_se3=DynamicStateSE3(
            velocity=Vector3D(x=float(info["ego_velo"]), y=0.0, z=0.0),
            acceleration=Vector3D(x=float(info["accelerate"]), y=0.0, z=0.0),
            angular_velocity=Vector3D(x=0.0, y=0.0, z=0.0),
        ),
    )


def _camera_metadata(
    camera_params: dict[str, Any],
) -> tuple[PinholeCameraMetadata, tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]]:
    """
    Builds the metadata of nuPlan's front camera as the policy trained on it, and the warp of HUGSIM's render to it.

    HUGSIM renders the camera without its lens. The image the policy reads is that render warped to the lens of the
    nuPlan rig saved next to the checkpoint, at the scale that keeps the render's resolution in the image center.

    Args:
        camera_params: the camera's entry in the step's cam_params.

    Returns:
        the pinhole camera metadata with its lens distortion, mounted relative to the vehicle frame of the rig, and
        the x and y pixel of the render that every pixel of the camera's image shows.
    """
    rig_file = Path(os.environ["CHECKPOINT_FILE"]).parent / f"sensor_rig_{_DATASET}.yaml"
    rig_modalities: dict[str, Any] = yaml.safe_load(rig_file.read_text())["modalities"]
    rig_camera = camera_metadata_from_dict(rig_modalities[get_modality_key(ModalityType.CAMERA, _CAMERA_ID)])
    assert isinstance(rig_camera, PinholeCameraMetadata), "nuPlan's front camera is a pinhole camera"
    assert rig_camera.intrinsics is not None, "nuPlan's front camera has intrinsics"
    assert rig_camera.distortion is not None, "nuPlan's front camera has a lens distortion"
    render = camera_params["intrinsic"]
    render_matrix = np.array(
        [
            [int(render["W"]) / (2 * math.tan(render["fovx"] / 2)), 0.0, float(render["cx"])],
            [0.0, int(render["H"]) / (2 * math.tan(render["fovy"] / 2)), float(render["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    scale = float(render_matrix[0, 0]) / rig_camera.intrinsics.fx
    width, height = round(rig_camera.width * scale), round(rig_camera.height * scale)
    intrinsics = PinholeIntrinsics(
        fx=rig_camera.intrinsics.fx * scale,
        fy=rig_camera.intrinsics.fy * scale,
        cx=rig_camera.intrinsics.cx * scale,
        cy=rig_camera.intrinsics.cy * scale,
    )
    lens_maps = cast(
        "tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]",
        cv2.initInverseRectificationMap(
            np.asarray(intrinsics.camera_matrix, dtype=np.float64),
            np.asarray(rig_camera.distortion.tolist(), dtype=np.float64),
            np.eye(3),
            render_matrix,
            (width, height),
            cv2.CV_32FC1,
        ),
    )
    metadata = PinholeCameraMetadata(
        camera_name=_CAMERA_NAME,
        camera_id=_CAMERA_ID,
        intrinsics=intrinsics,
        distortion=rig_camera.distortion,
        width=width,
        height=height,
        camera_to_imu_se3=PoseSE3.from_transformation_matrix(np.linalg.inv(camera_params["v2c"])),
        is_undistorted=False,
    )
    return metadata, lens_maps


def _plan_in_ego_frame(
    plan: CachedPlan,
    ego_pose_local: jt.Float64[npt.NDArray[np.float64], " 4"],
    time_us: int,
) -> jt.Float64[npt.NDArray[np.float64], "num_poses 2"]:
    """
    Samples the plan every 0.5 s after now, in the current ego frame.

    Args:
        plan: the plan, fixed in the global frame.
        ego_pose_local: the (x, y, z, yaw) of the ego in the global frame.
        time_us: the current simulation time.

    Returns:
        the (right, forward) positions relative to the ego.
    """
    sample_times_s = (time_us - plan.created_time_us) / 1e6 + np.arange(1, _NUM_PLAN_POSES + 1) * _PLAN_INTERVAL_S
    delta_x = np.interp(sample_times_s, plan.times_s, plan.positions_xy[:, 0]) - ego_pose_local[0]
    delta_y = np.interp(sample_times_s, plan.times_s, plan.positions_xy[:, 1]) - ego_pose_local[1]
    cos_yaw, sin_yaw = math.cos(ego_pose_local[3]), math.sin(ego_pose_local[3])
    forward = cos_yaw * delta_x + sin_yaw * delta_y
    left = -sin_yaw * delta_x + cos_yaw * delta_y
    return np.stack([-left, forward], axis=1)


def serve_episodes(port_file: Path) -> None:
    """
    Builds the policy once and drives the episodes that launch.sh hands over one at a time, until killed.

    Listens on a free localhost port, which it writes to the port file once the policy is built. A connection sends
    one episode folder and a newline; the answer "done" comes once the simulator ended that episode.

    Args:
        port_file: where to write the port.
    """
    device = torch.device("cuda:0")
    policy, replan_interval_us = load_policy(os.environ["CHECKPOINT_FILE"], device)
    target_points = os.environ.get("PY123D_GARAGE_HUGSIM_TARGET_POINTS") == "1"
    with socket.create_server(("127.0.0.1", 0)) as server:
        port_file.with_suffix(".tmp").write_text(str(server.getsockname()[1]))
        port_file.with_suffix(".tmp").rename(port_file)
        while True:
            connection, _ = server.accept()
            with connection, connection.makefile("rw") as stream:
                episode_dir = stream.readline().strip()
                with (
                    (Path(episode_dir) / "output.txt").open("a") as log,
                    contextlib.redirect_stdout(log),
                    contextlib.redirect_stderr(log),
                ):
                    try:
                        agent = GarageAgent(policy, replan_interval_us, device, Path(episode_dir), target_points)
                        serve(episode_dir, agent.step, name="py123d_garage")
                    except Exception:
                        traceback.print_exc()
                try:
                    stream.write("done\n")
                    stream.flush()
                except OSError:
                    pass


def main() -> None:
    if sys.argv[1] == "--serve":
        serve_episodes(Path(sys.argv[2]))
        return
    cuda_id, episode_dir = sys.argv[1:]
    device = torch.device(f"cuda:{cuda_id}")
    policy, replan_interval_us = load_policy(os.environ["CHECKPOINT_FILE"], device)
    agent = GarageAgent(
        policy,
        replan_interval_us,
        device,
        Path(episode_dir),
        os.environ.get("PY123D_GARAGE_HUGSIM_TARGET_POINTS") == "1",
    )
    serve(episode_dir, agent.step, name="py123d_garage")


if __name__ == "__main__":
    main()
