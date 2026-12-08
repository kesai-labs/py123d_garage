# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from dataclasses import dataclass, field

from omegaconf import MISSING


@dataclass
class CarlaPinholeCameraConfig:
    """One pinhole RGB camera: its mount in CARLA's vehicle frame (x forward, y right, z up) and its lens."""

    # 123D camera the images are stored as, e.g. pcam_f0.
    camera_id: str = MISSING
    # Mount position in meters.
    x: float = MISSING
    y: float = MISSING
    z: float = MISSING
    # Mount rotation in degrees.
    roll: float = MISSING
    pitch: float = MISSING
    yaw: float = MISSING
    # Image size in pixels.
    width: int = MISSING
    height: int = MISSING
    # Horizontal field of view in degrees.
    fov: float = MISSING


@dataclass
class CarlaFThetaCameraConfig:
    """
    One f-theta RGB camera, rendered by CARLA's ray-traced lens camera: its mount in CARLA's vehicle frame
    (x forward, y right, z up) and its lens. CARLA 1.0 only.
    """

    # 123D camera the images are stored as, e.g. ftcam_f0.
    camera_id: str = MISSING
    # Mount position in meters.
    x: float = MISSING
    y: float = MISSING
    z: float = MISSING
    # Mount rotation in degrees.
    roll: float = MISSING
    pitch: float = MISSING
    yaw: float = MISSING
    # Image size in pixels.
    width: int = MISSING
    height: int = MISSING
    # Principal point in pixels.
    cx: float = MISSING
    cy: float = MISSING
    # Six coefficients of the pixel radius as a polynomial of the angle to the optical axis in radians.
    forward_polynomial: list[float] = MISSING
    # Six coefficients of the angle to the optical axis in radians as a polynomial of the pixel radius.
    backward_polynomial: list[float] = MISSING


@dataclass
class CarlaLidarConfig:
    """
    One ray-cast lidar: its mount in CARLA's vehicle frame (x forward, y right, z up) and its beams. It sweeps its
    whole horizontal field of view once per 50 ms tick.
    """

    # 123D lidar the points are stored as, e.g. lidar_top.
    lidar_id: str = MISSING
    # Mount position in meters.
    x: float = MISSING
    y: float = MISSING
    z: float = MISSING
    # Mount rotation in degrees.
    roll: float = MISSING
    pitch: float = MISSING
    yaw: float = MISSING
    # Number of lasers, spread evenly from lower_fov to upper_fov.
    channels: int = MISSING
    # Elevation of the lowest and the highest laser in degrees.
    lower_fov: float = MISSING
    upper_fov: float = MISSING
    # Horizontal field of view in degrees, centered on the mount's x axis.
    horizontal_fov: float = 360.0
    # Maximum range in meters.
    range_m: float = MISSING
    # Rays cast per sweep; a ray that hits nothing returns no point.
    points_per_sweep: int = MISSING


@dataclass
class CarlaRadarConfig:
    """One radar: its mount in CARLA's vehicle frame (x forward, y right, z up) and its field of view."""

    # 123D radar the points are stored as, e.g. radar_front_left.
    radar_id: str = MISSING
    # Mount position in meters.
    x: float = MISSING
    y: float = MISSING
    z: float = MISSING
    # Mount rotation in degrees.
    roll: float = MISSING
    pitch: float = MISSING
    yaw: float = MISSING
    # Fields of view in degrees.
    horizontal_fov: float = MISSING
    vertical_fov: float = MISSING


@dataclass
class CarlaRigConfig:
    """An ego vehicle with its sensors in one CARLA version; data generation and evaluation mount the same rig."""

    # CARLA version: names the simulator under lib/carla/simulators and its benchmarks under lib/carla/benchmarks.
    carla_version: str = "1.0"
    # Blueprint of the ego vehicle.
    ego_blueprint: str = MISSING

    # Time between two stored camera frames; a multiple of the 50 ms tick.
    camera_interval_us: int = MISSING
    pinhole_cameras: list[CarlaPinholeCameraConfig] = field(default_factory=list)
    ftheta_cameras: list[CarlaFThetaCameraConfig] = field(default_factory=list)
    # Path tracer samples per pixel and tick of the f-theta cameras.
    ftheta_samples_per_pixel: int = 4
    # Time between two stored lidar sweeps; a multiple of the 50 ms tick.
    lidar_interval_us: int = MISSING
    # One lidar is stored under its own id, several as one merged lidar with the id of every point.
    lidars: list[CarlaLidarConfig] = field(default_factory=list)
    radars: list[CarlaRadarConfig] = field(default_factory=list)


@dataclass
class CarlaDataGenerationConfig(CarlaRigConfig):
    """
    Config of the CARLA data generation: the expert drives a routes file and writes every route as a 123D log. The
    ego state, the boxes and the traffic lights are stored at every 50 ms tick, the sensors at their intervals.
    """

    # -- Route and output --

    # Leaderboard routes XML the expert drives.
    routes_file: str = MISSING
    # 123D root the logs and the maps are written under.
    data_root: str = MISSING
    # 123D dataset name of the logs; also names the maps directory.
    dataset: str = "carla"
    # 123D split of the logs.
    split: str = MISSING

    # -- Expert and its traffic --

    # OpenGigaFlow policy weights (safetensors) that drive the ego and the traffic.
    expert_weights_file: str = MISSING
    # Traffic vehicles kept around the ego, within traffic_radius_m.
    num_traffic_vehicles: int = 40
    # Scripted pedestrians kept around the ego, within traffic_radius_m.
    num_pedestrians: int = 150
    traffic_radius_m: float = 120.0
    # Share of the traffic vehicles that are bicycles and motorbikes (half each).
    two_wheeler_fraction: float = 0.2
    # Traffic vehicles draw the randomized reward weights of the policy's training, careless drivers included.
    randomize_traffic_rewards: bool = False
    # The expert cycles the traffic lights as in the policy's training; off leaves them to CARLA.
    expert_traffic_light_phases: bool = True
    # Built road maps are kept here and reused; empty builds the map on every route.
    road_map_cache_dir: str = ""
    # The expert logs its traffic numbers at this interval.
    telemetry_interval_us: int = 10_000_000
    # A per-second trace of every agent and the route summary are written here; empty writes none.
    telemetry_dir: str = ""

    # -- Storage codecs of the 123D log writer --

    camera_codec: str = "av1"
    lidar_codec: str = "kedec"
    radar_codec: str = "draco"

    # -- Simulator connection --

    # TCP port of the CARLA server.
    port: int = 2000
    # TCP port of the CARLA traffic manager.
    traffic_manager_port: int = 8000
    # CARLA client timeout in seconds.
    timeout_s: float = 300.0
    # Continues an earlier run from the results.json in the output dir.
    resume: bool = False
