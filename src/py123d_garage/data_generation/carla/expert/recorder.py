# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""Writes a driven route as a 123D log."""

from __future__ import annotations

import io
import queue
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import carla
import numpy as np
import shapely.geometry as geom
from py123d.api.map.arrow.arrow_map_api import get_lru_cached_map_api
from py123d.api.map.arrow.arrow_map_writer import ArrowMapWriter
from py123d.api.scene.arrow.arrow_log_writer import ArrowLogWriter, SyncConfig
from py123d.api.scene.arrow.utils.log_writer_config import LogWriterConfig
from py123d.common.io.camera.video_codec_config import VideoCodecConfig
from py123d.common.io.lidar.point_cloud_codec_config import PointCloudCodecConfig
from py123d.datatypes import (
    BoxDetectionAttributes,
    BoxDetectionSE3,
    BoxDetectionsSE3,
    Lane,
    LogMetadata,
    MapLayer,
    MapMetadata,
    ModalityType,
    Timestamp,
    TrafficLightDetection,
    TrafficLightDetections,
    TrafficLightStatus,
)
from py123d.datatypes.detections.box_detections_metadata import BoxDetectionsSE3Metadata
from py123d.geometry import BoundingBoxSE3, Vector3D
from py123d.parser.opendrive import opendrive_map_parser
from py123d.parser.opendrive.opendrive_map_parser import iter_xodr_map_objects
from shapely.ops import substring

from py123d_garage.carla_help import carla_to_123d
from py123d_garage.carla_help.sensor_rig import TICK_US, CarlaSensorRig
from py123d_garage.config.schema.data_generation.carla_config import (
    CarlaDataGenerationConfig,
)
from py123d_garage.py123d_help.misc.carla_labels import CarlaBoxDetectionLabel

CARLA_MAPS_DIR = Path(opendrive_map_parser.__file__).parent / "carla_maps"

BOX_RADIUS_M = 80.0

LIGHT_RADIUS_M, LIGHT_PREFILTER_M = 80.0, 50.0

LANE_MATCH_M, LANE_START_M = 0.1, 5.0

ROUTE_EXTENSION_M = 100.0

# Ticks the writer thread may fall behind before record() waits for it.
PENDING_TICKS = 4


class _ActorReading:
    """An actor's pose, box and velocity at one tick, read the way the conversions read a carla.Actor."""

    def __init__(self, actor: carla.Actor, label: CarlaBoxDetectionLabel) -> None:
        self.id, self.label = actor.id, label
        self.transform, self.bounding_box, self.velocity = (
            actor.get_transform(),
            actor.bounding_box,
            actor.get_velocity(),
        )

    def get_transform(self) -> carla.Transform:
        return self.transform


def _box_label(actor: carla.Actor) -> CarlaBoxDetectionLabel | None:
    type_id = actor.type_id
    if type_id.startswith("walker.pedestrian"):
        return CarlaBoxDetectionLabel.WALKER
    if type_id.startswith("vehicle"):
        two_wheeler = actor.attributes.get("number_of_wheels") == "2"
        return CarlaBoxDetectionLabel.BICYCLE if two_wheeler else CarlaBoxDetectionLabel.CAR
    if type_id.startswith("static.prop"):
        return CarlaBoxDetectionLabel.STATIC
    return None


class ExpertRecorder:
    """Writes one route as a 123D log."""

    def __init__(
        self,
        config: CarlaDataGenerationConfig,
        vehicle: carla.Vehicle,
        world: carla.World,
        log_name: str,
        split: str,
    ) -> None:
        """
        Opens the log and converts the town's map if the data root has none.

        Args:
            config: the data generation config.
            vehicle: the ego vehicle.
            world: the CARLA world the ego drives in.
            log_name: name of the log.
            split: 123D split the log is written to.
        """
        self.config = config
        self.vehicle, self.world = vehicle, world
        data_root = Path(config.data_root)
        self.writer = ArrowLogWriter(
            log_writer_config=LogWriterConfig(
                force_log_conversion=True,
                camera_store_option=config.camera_codec,  # pyright: ignore[reportArgumentType]
                video_codec_config=VideoCodecConfig(
                    backend="auto",
                    frame_rate=round(1e6 / config.camera_interval_us),
                ),
                lidar_store_option="binary",
                lidar_codec=config.lidar_codec,
                encode_threads=2,
                lidar_codec_config=PointCloudCodecConfig(kedec_zstd_level=3),
                radar_store_option="binary",
                radar_codec=config.radar_codec,
            ),
            logs_root=data_root / "logs",
            sensors_root=data_root / "sensors",
            sync_config=SyncConfig(
                reference_column=f"{ModalityType.EGO_STATE_SE3.serialize()}.timestamp_us",
                direction="backward",
            ),
        )
        town = world.get_map().name.split("/")[-1].removesuffix("_Opt")
        map_metadata = MapMetadata(
            dataset=config.dataset,
            location=town.lower(),
            map_has_z=True,
            map_is_per_log=False,
        )
        maps_root = data_root / "maps"
        maps_root.mkdir(parents=True, exist_ok=True)
        map_writer = ArrowMapWriter(force_map_conversion=False, maps_root=maps_root, logs_root=data_root / "logs")
        if map_writer.reset(map_metadata):
            packaged_xodr = CARLA_MAPS_DIR / f"{town}.xodr.gz"
            xodr = packaged_xodr if packaged_xodr.exists() else io.BytesIO(world.get_map().to_opendrive().encode())
            for map_object in iter_xodr_map_objects(xodr):
                map_writer.write_map_object(map_object)
        map_writer.close()
        self.map_api = get_lru_cached_map_api(maps_root / config.dataset / f"{config.dataset}_{town.lower()}.arrow")
        self.writer.reset(
            LogMetadata(
                dataset=config.dataset,
                split=split,
                log_name=log_name,
                location=town.lower(),
                map_metadata=map_metadata,
            ),
        )

        self.rig = CarlaSensorRig(config, vehicle)
        self.box_metadata = BoxDetectionsSE3Metadata(box_detection_label_class=CarlaBoxDetectionLabel)
        self.lights = list(world.get_actors().filter("traffic.traffic_light"))
        self.light_lanes: dict[int, list[carla.Location]] = {}
        self.driven: list[tuple[float, float, float]] = []
        self.camera_phase_us: int | None = None
        self.jobs: queue.Queue[Callable[[], None] | None] = queue.Queue(maxsize=PENDING_TICKS)
        self.failure: BaseException | None = None
        self.worker = threading.Thread(target=self._work, name="expert-recorder", daemon=True)
        self.worker.start()

    def _work(self) -> None:
        while (job := self.jobs.get()) is not None:
            if self.failure is None:
                try:
                    job()
                except BaseException as error:
                    self.failure = error

    def _submit(self, job: Callable[[], None] | None) -> None:
        if self.failure is not None:
            raise RuntimeError("the recorder's writer thread failed") from self.failure
        self.jobs.put(job)

    def record(self, input_data: dict[str, tuple[int, Any]], step: int) -> None:
        """
        Writes one tick. Everything read from the simulator is read here, before the next tick moves it; the
        conversions and the writing run on the writer thread.

        Args:
            input_data: the leaderboard's sensor data of the tick, by sensor id.
            step: index of the tick.
        """
        timestamp = Timestamp.from_us(step * TICK_US)
        ego = self.rig.ego_state(timestamp)
        self.driven.append((ego.imu_se3.x, ego.imu_se3.y, ego.imu_se3.z))
        # The cameras deliver from the tick the leaderboard mounts them on; the lidar is stored on their ticks.
        if self.camera_phase_us is None and self.rig.has_camera_frames(input_data):
            self.camera_phase_us = timestamp.time_us % self.config.camera_interval_us
        lidar_tick = (timestamp.time_us - (self.camera_phase_us or 0)) % self.config.lidar_interval_us == 0
        actors = self._box_actors()
        points, statuses = self._light_points()

        def write() -> None:
            modalities = [
                ego,
                self._boxes(actors, timestamp),
                self._traffic_lights(points, statuses, timestamp),
                self.rig.lidar(input_data, timestamp) if lidar_tick else None,
                self.rig.radar(input_data, timestamp),
                *self.rig.cameras(input_data, timestamp, ego),
            ]
            for modality in modalities:
                if modality is not None:
                    self.writer.write_async(modality)

        self._submit(write)

    def _box_actors(self) -> list[_ActorReading]:
        ego_location = self.vehicle.get_location()
        actors: list[_ActorReading] = []
        for actor in self.world.get_actors():
            label = _box_label(actor)
            if (
                label is None
                or actor.id == self.vehicle.id
                or actor.get_location().distance(ego_location) > BOX_RADIUS_M
            ):
                continue
            actors.append(_ActorReading(actor, label))
        return actors

    def _boxes(self, actors: list[_ActorReading], timestamp: Timestamp) -> BoxDetectionsSE3:
        boxes: list[BoxDetectionSE3] = []
        centers = carla_to_123d.actor_center_poses(actors)  # pyright: ignore[reportArgumentType]
        for actor, center in zip(actors, centers, strict=True):
            extent = actor.bounding_box.extent
            velocity = actor.velocity
            boxes.append(
                BoxDetectionSE3(
                    attributes=BoxDetectionAttributes(label=actor.label, track_token=str(actor.id)),
                    bounding_box_se3=BoundingBoxSE3(
                        center_se3=center,
                        length=2 * extent.x,
                        width=2 * extent.y,
                        height=2 * extent.z,
                    ),
                    velocity_3d=Vector3D(x=velocity.x, y=-velocity.y, z=velocity.z),
                ),
            )
        return BoxDetectionsSE3(box_detections=boxes, timestamp=timestamp, metadata=self.box_metadata)

    def _light_points(self) -> tuple[list[geom.Point], list[TrafficLightStatus]]:
        ego_location = self.vehicle.get_location()
        points: list[geom.Point] = []
        statuses: list[TrafficLightStatus] = []
        for light in self.lights:
            if light.get_location().distance(ego_location) > LIGHT_RADIUS_M + LIGHT_PREFILTER_M:
                continue
            if light.id not in self.light_lanes:
                self.light_lanes[light.id] = [
                    waypoint.transform.location for waypoint in light.get_affected_lane_waypoints()
                ]
            status = carla_to_123d.traffic_light_status(light.state)
            for location in self.light_lanes[light.id]:
                if location.distance(ego_location) <= LIGHT_RADIUS_M:
                    points.append(geom.Point(location.x, -location.y))
                    statuses.append(status)
        return points, statuses

    def _traffic_lights(
        self,
        points: list[geom.Point],
        statuses: list[TrafficLightStatus],
        timestamp: Timestamp,
    ) -> TrafficLightDetections:
        detections: dict[Any, TrafficLightStatus] = {}
        if points:
            found = self.map_api.query_object_ids(points, [MapLayer.LANE], predicate="dwithin", distance=LANE_MATCH_M)
            for point_index, lane_ids in found.get(MapLayer.LANE, {}).items():
                for lane_id in lane_ids:
                    lane = self.map_api.get_map_object_in_layer(lane_id, MapLayer.LANE)
                    if not isinstance(lane, Lane) or lane.lane_group is None or lane.lane_group.intersection_id is None:
                        continue
                    line = lane.centerline.linestring
                    lane_start = substring(line, 0.0, min(LANE_START_M, line.length))
                    if lane_start.distance(points[point_index]) <= LANE_MATCH_M:
                        detections.setdefault(lane_id, statuses[point_index])
        return TrafficLightDetections(
            detections=[
                TrafficLightDetection(lane_id=lane_id, status=status) for lane_id, status in detections.items()
            ],
            timestamp=timestamp,
        )

    def close(self, dense_plan: list[tuple[carla.Transform, Any]]) -> None:
        """
        Stores the route and closes the log.

        Args:
            dense_plan: the leaderboard's interpolated route.
        """
        locations = [transform.location for transform, _ in dense_plan]
        waypoint = self.world.get_map().get_waypoint(locations[-1])
        for _ in range(int(ROUTE_EXTENSION_M)):
            next_waypoints = waypoint.next(1.0)
            if not next_waypoints:
                break
            waypoint = next_waypoints[0]
            locations.append(waypoint.transform.location)
        planned = np.array([[location.x, -location.y, location.z] for location in locations], np.float64)
        if self.driven:
            driven = np.array(self.driven, np.float64)
            nearest_index = int(np.argmin(np.linalg.norm(planned[:, :2] - driven[-1, :2], axis=1)))
            planned = np.concatenate([driven, planned[nearest_index + 1 :]])
        self._submit(None)
        self.worker.join()
        if self.failure is not None:
            raise RuntimeError("the recorder's writer thread failed") from self.failure
        self.writer.set_route(planned)
        self.writer.close()
