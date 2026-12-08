# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Leaderboard agent that drives CARLA with a garage policy."""

from __future__ import annotations

import math
import pickle
import queue
from typing import Any, ClassVar, cast

import carla
import numpy as np
import torch
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from py123d.datatypes import BaseModality, BaseModalityMetadata, LogMetadata, ModalityType, Timestamp
from py123d.datatypes.metadata.route_metadata import RouteMetadata
from py123d.datatypes.modalities.base_modality import get_modality_key
from py123d.datatypes.sensors.base_camera import Camera
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
from srunner.scenariomanager.timer import GameTime

from py123d_garage.api.abstract_policy import AnyPolicy
from py123d_garage.api.abstract_policy_tensors import AbstractPredictions, NavigationConditioning
from py123d_garage.carla_help.sensor_rig import TICK_US, CarlaSensorRig, SensorSpec, sensor_specs
from py123d_garage.common.config_help import load_evaluation_config, run_dir
from py123d_garage.common.config_help.preset_handling import call_preset
from py123d_garage.common.sensor.hood_swap import paste_hood
from py123d_garage.common.video_writer import VideoWriter
from py123d_garage.config.schema.data_generation.carla_config import CarlaRigConfig
from py123d_garage.config.schema.evaluation.carla_config import CarlaBenchmarkConfig
from py123d_garage.evaluation.carla.expert_traffic import ExpertTraffic
from py123d_garage.evaluation.carla.mpc import TrajectoryMpc
from py123d_garage.evaluation.help.policy_building import build_evaluation_policy
from py123d_garage.py123d_help.misc import provided_route_source_info
from py123d_garage.py123d_help.scene_api.online_scene_api import OnlineSceneAPI

ROUTE_RESOLUTION_M = 0.1
# The ego's place on the route is searched this far ahead of its last place.
ROUTE_SEARCH_M = 20.0
SHOWCASE_CRF = 16
# Vehicles and pedestrians this close to the ego are written to the prediction log with their simulator boxes.
ACTOR_LOG_RADIUS_M = 80.0


def get_entry_point() -> str:
    """
    The agent class the leaderboard instantiates from this module.

    Returns:
        the class name.
    """
    return "PolicyAgent"


class PolicyAgent(AutonomousAgent):
    """
    Runs a garage policy on the sensors of a rig preset and tracks its trajectory with model predictive control. The
    ego's pose comes from the simulator, not from GNSS and compass.
    """

    # Numbers each route's video directory across the agents this process builds.
    _routes_driven: ClassVar[int] = 0

    def setup(self, path_to_conf_file: str) -> None:
        """
        Loads the policy and the rig.

        Args:
            path_to_conf_file: unused; the config arrives through the PY123D_GARAGE_CONFIG environment variable.
        """
        del path_to_conf_file
        self.track = Track.MAP
        # The rig is the policy's, not one the challenge allows.
        self.validate_sensors = False
        self._config: CarlaBenchmarkConfig = load_evaluation_config(CarlaBenchmarkConfig, "evaluate_carla", args=[])
        self._rig_config = cast(CarlaRigConfig, call_preset(self._config.rig_preset))
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy: AnyPolicy = build_evaluation_policy(self._config.policy_config)
        self._policy = policy.to(self._device).eval()
        self._target_point_distances_m = policy.policy_config.required_target_point_distances_m
        self._front_camera_id = policy.policy_config.required_cameras[self._config.dataset][0]
        self._mpc = TrajectoryMpc(
            self._rig_config.ego_blueprint,
            list(policy.policy_config.trajectory_offsets_us),
            TICK_US / 1e6,
            self._config.steering_lookahead_s,
        )
        self._step = -1
        self._rig: CarlaSensorRig | None = None
        self._video_writer: VideoWriter | None = None
        self._front_camera_writer: VideoWriter | None = None
        self._traffic: ExpertTraffic | None = None
        self._showcase_cameras: dict[str, Any] = {}
        self._showcase_frames: queue.Queue[tuple[str, Any]] = queue.Queue()
        if self._config.front_camera_video or self._config.showcase_cameras:
            self._front_camera_writer = VideoWriter(
                run_dir() / f"route_{PolicyAgent._routes_driven:02d}",
                1,
                fps=1e6 / TICK_US,
                crf=SHOWCASE_CRF,
            )
        if self._config.visualization_interval:
            self._video_writer = VideoWriter(
                run_dir() / f"route_{PolicyAgent._routes_driven:02d}",
                self._config.visualization_interval,
                fps=1e6 / TICK_US / self._config.visualization_interval,
            )
        self._prediction_log: Any = None
        if self._config.prediction_log:
            route_dir = run_dir() / f"route_{PolicyAgent._routes_driven:02d}"
            route_dir.mkdir(parents=True, exist_ok=True)
            self._prediction_log = (route_dir / "predictions.pkl").open("wb")
        PolicyAgent._routes_driven += 1

    def set_global_plan(
        self,
        global_plan_gps: list[tuple[dict[str, float], Any]],
        global_plan_world_coord: list[tuple[Any, Any]],
    ) -> None:
        """
        Resamples the leaderboard's dense route into the 123D route polyline the policy is conditioned on.

        Args:
            global_plan_gps: the route as ({'lat', 'lon', 'z'}, road option) tuples.
            global_plan_world_coord: the same route in CARLA world coordinates.
        """
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        vertices = np.array(
            [
                [transform.location.x, -transform.location.y, transform.location.z]
                for transform, _ in global_plan_world_coord
            ],
            dtype=np.float64,
        )
        steps = np.linalg.norm(np.diff(vertices[:, :2], axis=0), axis=1)
        vertices = vertices[np.concatenate([[True], steps > 0.0])]
        # The polyline runs on past the destination along its final heading, so target points stay servable.
        heading = vertices[-1] - vertices[-2]
        vertices = np.concatenate([vertices, [vertices[-1] + heading / np.linalg.norm(heading[:2]) * 100.0]])
        arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(vertices[:, :2], axis=0), axis=1))])
        sample_arc_m = np.arange(int(arc_m[-1] / ROUTE_RESOLUTION_M) + 1, dtype=np.float64) * ROUTE_RESOLUTION_M
        polyline = np.stack([np.interp(sample_arc_m, arc_m, vertices[:, axis]) for axis in range(3)], axis=1)
        self._route_metadata = RouteMetadata(
            resolution_m=ROUTE_RESOLUTION_M,
            total_arc_m=float(sample_arc_m[-1]),
            polyline_x=polyline[:, 0].tolist(),
            polyline_y=polyline[:, 1].tolist(),
            polyline_z=polyline[:, 2].tolist(),
            cache_source_info=provided_route_source_info("carla leaderboard route"),
            source="provided",
        )
        self._route_xy = polyline[:, :2]
        self._dense_plan = global_plan_world_coord
        self._route_index = 0

    def sensors(self) -> list[SensorSpec]:
        """
        The rig's sensors; the cameras render at every tick.

        Returns:
            the leaderboard sensor specs.
        """
        specs = sensor_specs(self._rig_config, TICK_US)
        if self._config.camera_postprocess is not None:
            for spec in specs:
                if spec["type"].startswith("sensor.camera."):
                    spec["attributes"] = {
                        **spec.get("attributes", {}),
                        "enable_postprocess_effects": str(self._config.camera_postprocess).lower(),
                    }
        return specs

    def _mount(self) -> CarlaSensorRig:
        vehicle = CarlaDataProvider.get_hero_actor()
        rig = CarlaSensorRig(self._rig_config, vehicle, self._config.imu_on_ground)
        if self._config.expert_traffic_weights_file is not None:
            self._traffic = ExpertTraffic(
                vehicle,
                self._global_plan_world_coord,
                self._dense_plan,
                self._config.expert_traffic_weights_file,
                self._config.expert_traffic_vehicles,
                self._config.expert_traffic_pedestrians,
                self._config.expert_traffic_radius_m,
                self._config.road_map_cache_dir,
            )
        for name in self._config.showcase_cameras:
            camera = _showcase_camera(
                vehicle,
                name,
                self._config.showcase_camera_width,
                self._config.showcase_camera_height,
            )
            camera.listen(lambda image, name=name: self._showcase_frames.put((name, image)))
            self._showcase_cameras[name] = camera
        metadatas: dict[str, BaseModalityMetadata] = {
            get_modality_key(ModalityType.EGO_STATE_SE3): rig.ego_metadata,
            get_modality_key(ModalityType.LIDAR, rig.lidar_metadata.modality_id): rig.lidar_metadata,
        }
        for metadata in rig.camera_metadatas.values():
            metadatas[get_modality_key(ModalityType.CAMERA, metadata.camera_id)] = metadata
        self._scene_api = OnlineSceneAPI(
            log_metadata=LogMetadata(
                dataset=self._config.dataset,
                split="",
                log_name="",
                location=self._config.location,
            ),
            modality_metadatas=metadatas,
            iteration_interval_us=TICK_US,
            num_history_iterations=math.ceil(self._policy.policy_config.required_history_duration_us / TICK_US),
        )
        self._scene_api.set_route(self._route_metadata)
        return rig

    @torch.inference_mode()
    def run_step(self, input_data: dict[str, tuple[int, Any]], timestamp: float) -> carla.VehicleControl:
        """
        Runs one tick: observe, predict the trajectory, track it.

        Args:
            input_data: the leaderboard's sensor data of the tick, by sensor id.
            timestamp: game time in seconds.

        Returns:
            the vehicle control to apply.
        """
        del timestamp
        self._step += 1
        if self._rig is None:
            self._rig = self._mount()
        rig = self._rig
        if self._traffic is not None:
            self._traffic.step()
        self._write_showcase_frames()
        tick = Timestamp.from_us(self._step * TICK_US)
        ego = rig.ego_state(tick)
        modalities: dict[str, BaseModality] = {get_modality_key(ModalityType.EGO_STATE_SE3): ego}
        lidar = rig.lidar(input_data, tick)
        if lidar is not None:
            modalities[get_modality_key(ModalityType.LIDAR, rig.lidar_metadata.modality_id)] = lidar
        for camera in rig.cameras(input_data, tick, ego):
            if (
                self._config.front_camera_video
                and self._front_camera_writer is not None
                and camera.metadata.camera_id == self._front_camera_id
            ):
                self._front_camera_writer.write({"front_camera": torch.from_numpy(camera.image)})
            if self._config.ego_hood is not None and camera.metadata.camera_id == self._front_camera_id:
                camera = Camera(
                    metadata=camera.metadata,
                    image=paste_hood(camera.image, self._config.ego_hood, None, self._device),
                    camera_to_global_se3=camera.camera_to_global_se3,
                    timestamp=camera.timestamp,
                )
            modalities[get_modality_key(ModalityType.CAMERA, camera.metadata.camera_id)] = camera
        # The ego's place on the route only moves forward, so a route that crosses itself keeps its order.
        window = self._route_xy[self._route_index : self._route_index + int(ROUTE_SEARCH_M / ROUTE_RESOLUTION_M)]
        self._route_index += int(np.argmin(np.linalg.norm(window - ego.imu_se3.array[:2], axis=1)))
        self._scene_api.append(tick.time_us, modalities, self._route_index * ROUTE_RESOLUTION_M)

        scene_api = self._scene_api.snapshot()
        navigation = NavigationConditioning.from_scene(
            scene_api,
            self._target_point_distances_m,
            nan_past_route_end=True,
        )
        features = self._policy.build_features(scene_api, {}).apply(lambda tensor: tensor.unsqueeze(0))
        batched_navigation = navigation.apply(lambda tensor: tensor.unsqueeze(0))
        self._last_target_points = navigation.target_points.float().cpu().numpy()
        predictions = self._policy.forward(features.to(self._device), batched_navigation.to(self._device))
        trajectory_se2 = predictions.ego_trajectory_se2[0].float().cpu().numpy().astype(np.float64)
        if self._prediction_log is not None:
            self._log_predictions(ego.imu_se3.transformation_matrix, trajectory_se2, predictions)

        if self._video_writer is not None and self._video_writer.is_record_tick(self._step):
            self._video_writer.write(
                self._policy.visualize_batch(features, None, batched_navigation, predictions, scene_api),
            )

        dynamic_state = ego.dynamic_state_se3
        assert dynamic_state is not None
        steer, throttle, brake = self._mpc.step(
            trajectory_se2[:, :2],
            float(dynamic_state.velocity_3d.x),
            rig.vehicle.get_control().gear,
        )
        return carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)

    def _log_predictions(self, ego_to_global: Any, trajectory_se2: Any, predictions: AbstractPredictions) -> None:
        current_boxes = predictions.current_boxes_vehicle_system
        boxes = None if current_boxes is None else current_boxes[0]
        hero = CarlaDataProvider.get_hero_actor()
        hero_location = hero.get_location()
        actors = []
        for actor in CarlaDataProvider.get_world().get_actors():
            if not actor.type_id.startswith(("vehicle.", "walker.pedestrian")) or actor.id == hero.id:
                continue
            location = actor.get_location()
            if location.distance(hero_location) > ACTOR_LOG_RADIUS_M:
                continue
            box = actor.bounding_box
            actors.append(
                [
                    *np.array(actor.get_transform().get_matrix()).ravel(),
                    box.location.x,
                    box.location.y,
                    box.location.z,
                    box.extent.x,
                    box.extent.y,
                    box.extent.z,
                    1.0 if actor.type_id.startswith("walker") else 0.0,
                ],
            )
        pickle.dump(
            {
                "kind": "prediction",
                "frame": GameTime.get_frame(),
                "step": self._step,
                "ego_to_global": ego_to_global,
                "trajectory_se2": trajectory_se2,
                "plan_outputs": {
                    name: output[0].float().cpu().numpy() for name, output in predictions.plan_outputs.items()
                },
                "boxes": boxes,
                "target_points": self._last_target_points,
                "actors": np.array(actors, np.float32).reshape(-1, 23),
            },
            self._prediction_log,
        )
        self._prediction_log.flush()

    def _write_showcase_frames(self) -> None:
        while not self._showcase_frames.empty():
            name, image = self._showcase_frames.get()
            if self._prediction_log is not None:
                pickle.dump(
                    {
                        "kind": f"{name}_camera",
                        "frame": image.frame,
                        "camera_to_world": np.array(image.transform.get_matrix()),
                        "fov_deg": float(image.fov),
                        "width": image.width,
                        "height": image.height,
                    },
                    self._prediction_log,
                )
            if self._front_camera_writer is not None:
                bgra = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
                self._front_camera_writer.write({f"{name}_camera": torch.from_numpy(bgra[:, :, 2::-1].copy())})

    def destroy(self) -> None:
        """Finalizes the videos, removes the expert's traffic and releases the policy and its device memory."""
        for camera in self._showcase_cameras.values():
            camera.stop()
        self._write_showcase_frames()
        for camera in self._showcase_cameras.values():
            camera.destroy()
        self._showcase_cameras = {}
        if self._traffic is not None:
            self._traffic.destroy()
            self._traffic = None
        if self._video_writer is not None:
            self._video_writer.close()
        if self._front_camera_writer is not None:
            self._front_camera_writer.close()
        if self._prediction_log is not None:
            self._prediction_log.close()
            self._prediction_log = None
        # The leaderboard calls destroy() even when setup() failed before the policy was built.
        if hasattr(self, "_policy"):
            del self._policy
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Mount, field of view and attachment of each showcase camera, relative to the ego actor's origin.
SHOWCASE_CAMERAS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float], float, str]] = {
    "chase": ((-7.5, 0.0, 2.6), (-9.0, 0.0, 0.0), 75.0, "Rigid"),
    "cabin": ((0.1, -0.37, 1.22), (-6.0, 0.0, 0.0), 100.0, "Rigid"),
}


def _showcase_camera(vehicle: Any, name: str, width: int, height: int) -> Any:
    """
    An RGB camera of SHOWCASE_CAMERAS on the ego.

    Args:
        vehicle: the ego actor.
        name: the camera's name in SHOWCASE_CAMERAS.
        width: image width in pixels.
        height: image height in pixels.

    Returns:
        the camera actor, not yet listening.
    """
    (x, y, z), (pitch, yaw, roll), fov_deg, attachment = SHOWCASE_CAMERAS[name]
    world = vehicle.get_world()
    blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
    blueprint.set_attribute("image_size_x", str(width))
    blueprint.set_attribute("image_size_y", str(height))
    blueprint.set_attribute("fov", str(fov_deg))
    return world.spawn_actor(
        blueprint,
        carla.Transform(
            carla.Location(x=x, y=y, z=z),  # pyright: ignore[reportCallIssue]
            carla.Rotation(pitch=pitch, yaw=yaw, roll=roll),  # pyright: ignore[reportCallIssue]
        ),
        attach_to=vehicle,
        attachment_type=getattr(carla.AttachmentType, attachment),  # pyright: ignore[reportAttributeAccessIssue]
    )
