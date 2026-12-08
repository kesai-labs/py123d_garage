# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

"""A rig config as leaderboard sensors, and the leaderboard's sensor data as 123D modalities."""

from __future__ import annotations

from typing import Any

import carla
import cv2
import jaxtyping as jt
import numpy as np
import numpy.typing as npt
from py123d.datatypes import (
    DynamicStateSE3,
    EgoStateSE3,
    PinholeCameraMetadata,
    PinholeIntrinsics,
    Timestamp,
)
from py123d.datatypes.sensors.base_camera import Camera, CameraID
from py123d.datatypes.sensors.ftheta_camera import FThetaCameraMetadata, FThetaIntrinsics
from py123d.datatypes.sensors.lidar import Lidar, LidarFeature, LidarID, LidarMergedMetadata, LidarMetadata
from py123d.datatypes.sensors.radar import Radar, RadarFeature, RadarID, RadarMergedMetadata, RadarMetadata
from py123d.geometry import PoseSE3, Vector3D
from py123d.geometry.transform import rel_to_abs_se3

from py123d_garage.carla_help import carla_to_123d
from py123d_garage.config.schema.data_generation.carla_config import (
    CarlaFThetaCameraConfig,
    CarlaLidarConfig,
    CarlaPinholeCameraConfig,
    CarlaRadarConfig,
    CarlaRigConfig,
)

TICK_US = 50_000

RADIAL_VELOCITY_FEATURE = "radial_velocity"

SensorSpec = dict[str, Any]


def _camera_sensor_id(camera_id: str) -> str:
    return f"camera_{camera_id}"


def _ftheta_corner_angle_deg(camera: CarlaFThetaCameraConfig) -> float:
    corner_radius = np.hypot(max(camera.cx, camera.width - camera.cx), max(camera.cy, camera.height - camera.cy))
    return float(np.rad2deg(np.polynomial.polynomial.polyval(corner_radius, camera.backward_polynomial)))


def sensor_specs(config: CarlaRigConfig, camera_interval_us: int) -> list[SensorSpec]:
    """
    Describes the rig to the leaderboard.

    Args:
        config: the rig.
        camera_interval_us: time between two camera frames; a multiple of the tick.

    Returns:
        the leaderboard sensor specs; the lidars and radars deliver at every tick.
    """
    pinhole_cameras: list[SensorSpec] = [
        {
            "type": "sensor.camera.rgb",
            "id": _camera_sensor_id(camera.camera_id),
            "x": camera.x,
            "y": camera.y,
            "z": camera.z,
            "roll": camera.roll,
            "pitch": camera.pitch,
            "yaw": camera.yaw,
            "width": camera.width,
            "height": camera.height,
            "fov": camera.fov,
            "sensor_tick": camera_interval_us / 1e6,
        }
        for camera in config.pinhole_cameras
    ]
    ftheta_cameras: list[SensorSpec] = [
        {
            "type": "sensor.camera.rt_lens",
            "id": _camera_sensor_id(camera.camera_id),
            "x": camera.x,
            "y": camera.y,
            "z": camera.z,
            "roll": camera.roll,
            "pitch": camera.pitch,
            "yaw": camera.yaw,
            "width": camera.width,
            "height": camera.height,
            "sensor_tick": camera_interval_us / 1e6,
            "attributes": {
                "camera_model": "ftheta",
                "distortion_coeffs": ",".join(repr(coefficient) for coefficient in camera.backward_polynomial),
                # With this focal length CARLA reads the polynomial's radius in pixels.
                "fx": repr(1.0 / camera.width),
                "cx": repr(camera.cx / camera.width),
                "cy": repr(camera.cy / camera.height),
                # CARLA's own coverage estimate stops short of the image corners and smears the rest.
                "theta_max_deg": repr(_ftheta_corner_angle_deg(camera)),
                "samples_per_pixel": str(config.ftheta_samples_per_pixel),
            },
        }
        for camera in config.ftheta_cameras
    ]
    lidars: list[SensorSpec] = [
        {
            "type": "sensor.lidar.ray_cast",
            "id": f"lidar_{lidar.lidar_id}",
            "x": lidar.x,
            "y": lidar.y,
            "z": lidar.z,
            "roll": lidar.roll,
            "pitch": lidar.pitch,
            "yaw": lidar.yaw,
            "attributes": {
                "channels": str(lidar.channels),
                "lower_fov": repr(lidar.lower_fov),
                "upper_fov": repr(lidar.upper_fov),
                "horizontal_fov": repr(lidar.horizontal_fov),
                "range": repr(lidar.range_m),
                # One rotation per tick: every tick delivers the whole sweep.
                "rotation_frequency": repr(1e6 / TICK_US),
                "points_per_second": str(round(lidar.points_per_sweep * 1e6 / TICK_US)),
                "dropoff_general_rate": "0.0",
                "dropoff_intensity_limit": "0.0",
                "dropoff_zero_intensity": "0.0",
            },
        }
        for lidar in config.lidars
    ]
    radars: list[SensorSpec] = [
        {
            "type": "sensor.other.radar",
            "id": f"radar_{radar.radar_id}",
            "x": radar.x,
            "y": radar.y,
            "z": radar.z,
            "roll": radar.roll,
            "pitch": radar.pitch,
            "yaw": radar.yaw,
            "horizontal_fov": radar.horizontal_fov,
            "vertical_fov": radar.vertical_fov,
        }
        for radar in config.radars
    ]
    return [*pinhole_cameras, *ftheta_cameras, *lidars, *radars]


class CarlaSensorRig:
    """The rig mounted on one ego vehicle: its 123D metadata, and each tick's sensor data as 123D modalities."""

    def __init__(self, config: CarlaRigConfig, vehicle: carla.Vehicle, imu_on_ground: bool = False) -> None:
        """
        Measures the ego and builds the metadata of its sensors.

        Args:
            config: the rig.
            vehicle: the ego vehicle the leaderboard mounted the rig on.
            imu_on_ground: the IMU origin lies on the ground under the rear axle instead of at axle height.
        """
        self.config, self.vehicle = config, vehicle
        self.ego_metadata = carla_to_123d.ego_metadata(vehicle, imu_on_ground)
        self.camera_metadatas: dict[str, PinholeCameraMetadata | FThetaCameraMetadata] = {}
        for camera in config.pinhole_cameras:
            camera_id = CameraID.deserialize(camera.camera_id)
            # https://github.com/carla-simulator/carla/issues/56
            focal_length = camera.width / (2.0 * np.tan(camera.fov * np.pi / 360.0))
            self.camera_metadatas[camera.camera_id] = PinholeCameraMetadata(
                camera_name=str(camera_id),
                camera_id=camera_id,
                intrinsics=PinholeIntrinsics(
                    fx=focal_length,
                    fy=focal_length,
                    cx=camera.width / 2.0,
                    cy=camera.height / 2.0,
                ),
                distortion=None,
                width=camera.width,
                height=camera.height,
                camera_to_imu_se3=carla_to_123d.camera_to_imu(self._mount_to_imu(camera)),
                is_undistorted=True,
            )
        for camera in config.ftheta_cameras:
            camera_id = CameraID.deserialize(camera.camera_id)
            self.camera_metadatas[camera.camera_id] = FThetaCameraMetadata(
                camera_name=str(camera_id),
                camera_id=camera_id,
                intrinsics=FThetaIntrinsics(
                    cx=camera.cx,
                    cy=camera.cy,
                    fw_poly=np.array(camera.forward_polynomial, np.float64),
                    bw_poly=np.array(camera.backward_polynomial, np.float64),
                ),
                width=camera.width,
                height=camera.height,
                camera_to_imu_se3=carla_to_123d.camera_to_imu(self._mount_to_imu(camera)),
            )
        lidar_metadatas = {
            LidarID.deserialize(lidar.lidar_id): LidarMetadata(
                lidar_name=str(LidarID.deserialize(lidar.lidar_id)),
                lidar_id=LidarID.deserialize(lidar.lidar_id),
                lidar_to_imu_se3=self._mount_to_imu(lidar),
            )
            for lidar in config.lidars
        }
        # One lidar is served under its own id, several as one merged lidar with the id of every point.
        self.lidar_metadata: LidarMetadata | LidarMergedMetadata = (
            next(iter(lidar_metadatas.values()))
            if len(lidar_metadatas) == 1
            else LidarMergedMetadata(lidar_metadata_dict=lidar_metadatas)
        )
        self.radar_metadata = RadarMergedMetadata(
            radar_metadata_dict={
                RadarID.deserialize(radar.radar_id): RadarMetadata(
                    radar_name=str(RadarID.deserialize(radar.radar_id)),
                    radar_id=RadarID.deserialize(radar.radar_id),
                    radar_to_imu_se3=self._mount_to_imu(radar),
                )
                for radar in config.radars
            },
        )

    def _mount_to_imu(
        self,
        mount: CarlaPinholeCameraConfig | CarlaFThetaCameraConfig | CarlaLidarConfig | CarlaRadarConfig,
    ) -> PoseSE3:
        return carla_to_123d.mount_to_imu(
            mount.x,
            mount.y,
            mount.z,
            mount.roll,
            mount.pitch,
            mount.yaw,
            self.vehicle,
            self.ego_metadata,
        )

    def _points_to_imu(
        self,
        points: jt.Float[npt.NDArray, "N 3"],
        mount: CarlaLidarConfig | CarlaRadarConfig,
    ) -> jt.Float32[npt.NDArray, "N 3"]:
        rotation = carla_to_123d.mount_rotation(mount.roll, mount.pitch, mount.yaw)
        points = (rotation @ points.T).T
        points[:, 1] = -points[:, 1]
        points += self._mount_to_imu(mount).array[:3]
        return points.astype(np.float32)

    def has_camera_frames(self, input_data: dict[str, tuple[int, Any]]) -> bool:
        """
        Tells whether the cameras delivered this tick; they deliver only on the ticks of their interval.

        Args:
            input_data: the leaderboard's sensor data of the tick, by sensor id.

        Returns:
            whether the tick carries camera frames.
        """
        return any(_camera_sensor_id(camera_id) in input_data for camera_id in self.camera_metadatas)

    def ego_state(self, timestamp: Timestamp) -> EgoStateSE3:
        """
        Reads the ego's state from the simulator.

        Args:
            timestamp: time of the tick.

        Returns:
            the ego state, with its velocities in the ego frame.
        """
        transform = self.vehicle.get_transform()
        axes = (transform.get_forward_vector(), transform.get_right_vector(), transform.get_up_vector())

        def in_ego_frame(vector: carla.Vector3D) -> tuple[float, float, float]:
            x, y, z = (vector.x * axis.x + vector.y * axis.y + vector.z * axis.z for axis in axes)
            return x, -y, z

        velocity = in_ego_frame(self.vehicle.get_velocity())
        acceleration = in_ego_frame(self.vehicle.get_acceleration())
        # CARLA gives angular velocity in degrees per second; ISO 8855 turns pitch and yaw the other way.
        roll_rate, pitch_rate, yaw_rate = np.deg2rad(in_ego_frame(self.vehicle.get_angular_velocity()))
        return EgoStateSE3.from_center(
            center_se3=carla_to_123d.actor_center_pose(self.vehicle),
            metadata=self.ego_metadata,
            timestamp=timestamp,
            dynamic_state_se3=DynamicStateSE3(
                velocity=Vector3D(x=velocity[0], y=velocity[1], z=velocity[2]),
                acceleration=Vector3D(x=acceleration[0], y=acceleration[1], z=acceleration[2]),
                angular_velocity=Vector3D(x=float(roll_rate), y=float(pitch_rate), z=float(-yaw_rate)),
            ),
        )

    def lidar(self, input_data: dict[str, tuple[int, Any]], timestamp: Timestamp) -> Lidar | None:
        """
        Converts the tick's lidar sweeps.

        Args:
            input_data: the leaderboard's sensor data of the tick, by sensor id.
            timestamp: time of the tick.

        Returns:
            the sweep in the rear-axle frame without the points on the ego, or None when no point is left.
        """
        points_per_lidar, ids_per_lidar = [], []
        for lidar in self.config.lidars:
            points = self._points_to_imu(input_data[f"lidar_{lidar.lidar_id}"][1][:, :3], lidar)
            center_x = points[:, 0] - self.ego_metadata.rear_axle_to_center_longitudinal
            points = points[
                (np.abs(center_x) > self.ego_metadata.half_length)
                | (np.abs(points[:, 1]) > self.ego_metadata.half_width)
            ]
            points_per_lidar.append(points)
            ids_per_lidar.append(np.full(len(points), int(LidarID.deserialize(lidar.lidar_id).value), np.uint8))
        if sum(len(points) for points in points_per_lidar) == 0:
            return None
        return Lidar(
            timestamp=timestamp,
            timestamp_end=timestamp,
            metadata=self.lidar_metadata,
            point_cloud_3d=np.concatenate(points_per_lidar),
            point_cloud_features={LidarFeature.IDS.serialize(): np.concatenate(ids_per_lidar)},
        )

    def radar(self, input_data: dict[str, tuple[int, Any]], timestamp: Timestamp) -> Radar | None:
        """
        Converts the tick's radar detections.

        Args:
            input_data: the leaderboard's sensor data of the tick, by sensor id.
            timestamp: time of the tick.

        Returns:
            the detections of all radars in the rear-axle frame, or None when there is none.
        """
        points_per_radar, velocities_per_radar, ids_per_radar = [], [], []
        for radar in self.config.radars:
            # The leaderboard flips CARLA's detection columns to depth, altitude, azimuth, velocity.
            depth, altitude, azimuth, velocity = input_data[f"radar_{radar.radar_id}"][1].T
            points = np.stack(
                [
                    depth * np.cos(azimuth) * np.cos(altitude),
                    depth * np.sin(azimuth) * np.cos(altitude),
                    depth * np.sin(altitude),
                ],
                axis=1,
            )
            points_per_radar.append(self._points_to_imu(points, radar))
            velocities_per_radar.append(velocity.astype(np.float32))
            ids_per_radar.append(np.full(len(points), int(RadarID.deserialize(radar.radar_id).value), np.uint8))
        if sum(len(points) for points in points_per_radar) == 0:
            return None
        return Radar(
            timestamp=timestamp,
            metadata=self.radar_metadata,
            point_cloud_3d=np.concatenate(points_per_radar),
            point_cloud_features={
                RadarFeature.IDS.serialize(): np.concatenate(ids_per_radar),
                RADIAL_VELOCITY_FEATURE: np.concatenate(velocities_per_radar),
            },
        )

    def cameras(self, input_data: dict[str, tuple[int, Any]], timestamp: Timestamp, ego: EgoStateSE3) -> list[Camera]:
        """
        Converts the tick's camera frames.

        Args:
            input_data: the leaderboard's sensor data of the tick, by sensor id.
            timestamp: time of the tick.
            ego: the ego state of the tick.

        Returns:
            the RGB frames of the cameras that delivered this tick.
        """
        cameras: list[Camera] = []
        for camera_id, metadata in self.camera_metadatas.items():
            if _camera_sensor_id(camera_id) not in input_data:
                continue
            cameras.append(
                Camera(
                    metadata=metadata,
                    image=cv2.cvtColor(input_data[_camera_sensor_id(camera_id)][1], cv2.COLOR_BGRA2RGB),
                    camera_to_global_se3=rel_to_abs_se3(origin=ego.imu_se3, pose_se3=metadata.camera_to_imu_se3),
                    timestamp=timestamp,
                ),
            )
        return cameras
