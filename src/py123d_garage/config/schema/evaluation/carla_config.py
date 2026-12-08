# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KE:SAI

from __future__ import annotations

from dataclasses import dataclass, field

from omegaconf import MISSING
from typing_extensions import override

from py123d_garage.api.abstract_benchmark_config import AbstractBenchmarkConfig
from py123d_garage.config.schema.policy.policy_config import EvaluationPolicyConfig
from py123d_garage.datatypes.numerics import PositiveInt


@dataclass
class CarlaBenchmarkConfig(AbstractBenchmarkConfig):
    """Config of the CARLA leaderboard evaluation."""

    # -- Config objects --

    # The policy under evaluation; evaluation_checkpoint_files select its weights.
    policy_config: EvaluationPolicyConfig = field(default_factory=EvaluationPolicyConfig)

    # -- Atomic settings --

    # Leaderboard routes XML the evaluator drives.
    routes_file: str = MISSING
    # The ego vehicle, its sensors and the CARLA version: a data generation preset, as module:function.
    rig_preset: str = MISSING
    # Dataset name written into the live scene's log metadata; the policy reads the sensors it has for this dataset.
    dataset: str = MISSING
    # Town name written into the live scene's log metadata.
    location: str = ""
    # Writes the front camera's raw frames at its full size at every tick to front_camera.mp4 next to the drive video.
    front_camera_video: bool = False
    # The cameras' post-process effects (bloom, lens flare, auto exposure of CARLA's camera profile); None keeps the
    # blueprint's default.
    camera_postprocess: bool | None = None
    # Ego-hood overlay from common/sensor/assets/ego_hoods pasted onto the front camera; None leaves the frame as it is.
    ego_hood: str | None = None
    # Puts the ego frame's origin on the ground under the rear axle, as physical-ai-av and nurec do; False keeps it at
    # axle height, as nuplan does.
    imu_on_ground: bool = False
    # Steers at the trajectory's point this many seconds of the current speed ahead (pure pursuit) instead of the model
    # predictive control's curvature; 0 keeps the model predictive control.
    steering_lookahead_s: float = 0.0
    # Cameras of evaluation/carla/agent.py SHOWCASE_CAMERAS (chase, cabin) written at every tick to <name>_camera.mp4.
    showcase_cameras: list[str] = field(default_factory=list)
    showcase_camera_width: int = 1920
    showcase_camera_height: int = 1080
    # Appends the policy's trajectory, plan outputs (path, waypoints), boxes and target points, the ego pose and the showcase cameras' poses of every tick
    # to predictions.pkl, for overlays drawn afterwards.
    prediction_log: bool = False
    # The data generation expert's weights: when set, the expert drives the traffic, the pedestrians and the traffic
    # lights, and the leaderboard spawns no traffic of its own.
    expert_traffic_weights_file: str | None = None
    # Traffic vehicles and pedestrians the expert keeps within expert_traffic_radius_m of the ego.
    expert_traffic_vehicles: int = 40
    expert_traffic_pedestrians: int = 150
    expert_traffic_radius_m: float = 120.0
    # Built road maps of the expert are kept here and reused; empty builds the map on every route.
    road_map_cache_dir: str = ""
    # Writes a drive video every n-th tick; 0 disables the recording.
    visualization_interval: int = 0
    # TCP port of the CARLA server.
    port: int = 2000
    # TCP port of the CARLA traffic manager.
    traffic_manager_port: int = 8000
    # CARLA client timeout in seconds.
    timeout_s: float = 300.0
    # Continues an earlier run from the results.json in the output dir.
    resume: bool = False

    # -- The CARLA leaderboard protocol, hard-coded --

    @property
    @override
    def required_trajectory_horizon_us(self) -> PositiveInt:
        """Horizon of the agent's model predictive control; replanning happens every tick."""
        return 2_000_000

    @property
    @override
    def served_ego_state_interval_us(self) -> PositiveInt:
        """The leaderboard ticks at CARLA_FPS."""
        return 50_000

    @property
    @override
    def served_camera_interval_us(self) -> PositiveInt:
        """The leaderboard ticks at CARLA_FPS."""
        return 50_000

    @property
    @override
    def served_lidar_interval_us(self) -> PositiveInt:
        """The leaderboard ticks at CARLA_FPS."""
        return 50_000
